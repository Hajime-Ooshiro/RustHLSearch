mod bitmask;
mod output;
mod primes;
mod rocksdb_output;
mod search;

use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle};
use log::{info, LevelFilter};
use output::with_timestamp;
use primes::{generate_primes, MAX_PRIME};
use search::{
    build_shift_table, SearchConfig, SearchMode, SearchResult, State, DEFAULT_CHECKPOINT_INTERVAL,
    DEFAULT_TARGET, DEFAULT_TARGET_DEPTH,
};
use serde::Serialize;
use simple_logger::SimpleLogger;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

const CHECKPOINT_FILENAME: &str = "checkpoint.json";
const DEFAULT_COLS: usize = 3159;

#[derive(Serialize)]
struct OutputFile<'a> {
    config: OutputConfig<'a>,
    result: SearchResult,
}

#[derive(Serialize)]
struct OutputConfig<'a> {
    mode: &'a str,
    #[serde(flatten)]
    settings: SearchConfig,
    elapsed: String,
}

#[derive(Parser, Debug)]
#[command(author, version, about = "HLSearch: 素数シフト探索プログラム (Rust版)", long_about = None)]
pub struct Cli {
    #[arg(short, long, default_value_t = 8, help = "探索する階層数")]
    pub depth: usize,

    #[arg(
        short = 'c',
        long,
        value_name = "DEPTH",
        help = "指定深さで子ノードのないノードをDBから削除"
    )]
    pub cut: Option<usize>,

    #[arg(
        short,
        long,
        value_enum,
        default_value_t = SearchMode::Parallel,
        help = "探索モード (sequential | parallel)"
    )]
    pub mode: SearchMode,

    #[arg(short, long, default_value = ".", help = "出力ディレクトリ")]
    pub output_dir: PathBuf,

    #[arg(long, default_value_t = DEFAULT_COLS, help = "対象列数")]
    pub cols: usize,

    #[arg(long, default_value_t = DEFAULT_TARGET, help = "枝刈り・一致判定の目標値")]
    pub target: usize,

    #[arg(
        long,
        default_value_t = DEFAULT_TARGET_DEPTH,
        help = "ターゲット一致を記録する深さ"
    )]
    pub target_depth: usize,

    #[arg(
        long,
        default_value_t = DEFAULT_CHECKPOINT_INTERVAL,
        help = "チェックポイント保存周期 (ノード数)"
    )]
    pub checkpoint_interval: u64,
}

impl Cli {
    fn validate(&self, available_primes: usize) -> Result<(), String> {
        if self.depth == 0 {
            return Err("depth must be at least 1".to_string());
        }
        if let Some(cut_depth) = self.cut {
            if cut_depth == 0 || cut_depth > self.depth {
                return Err(format!(
                    "cut ({cut_depth}) must be between 1 and depth ({})",
                    self.depth
                ));
            }
        }
        if self.checkpoint_interval == 0 {
            return Err("checkpoint-interval must be at least 1".to_string());
        }
        if self.cols == 0 {
            return Err("cols must be at least 1".to_string());
        }
        if self.target_depth == 0 {
            return Err("target-depth must be at least 1".to_string());
        }
        if self.target_depth > available_primes {
            return Err(format!(
                "target-depth ({}) cannot exceed available primes ({})",
                self.target_depth, available_primes
            ));
        }
        if self.depth > available_primes {
            return Err(format!(
                "depth ({}) cannot exceed available primes ({})",
                self.depth, available_primes
            ));
        }
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    SimpleLogger::new().with_level(LevelFilter::Info).init()?;
    let cli = Cli::parse();
    let interrupted = Arc::new(AtomicBool::new(false));
    {
        let interrupted = Arc::clone(&interrupted);
        ctrlc::set_handler(move || {
            interrupted.store(true, Ordering::SeqCst);
        })?;
    }
    let all_primes = generate_primes(MAX_PRIME);

    if let Err(message) = cli.validate(all_primes.len()) {
        eprintln!("エラー: {}", message);
        std::process::exit(1);
    }

    let primes = all_primes;

    info!("HLSearch (Rust) 開始");
    info!(
        "設定: mode={:?} depth={} primes={}",
        cli.mode,
        cli.depth,
        primes.len()
    );

    let start_time = Instant::now();
    let shift_table = build_shift_table(&primes[..cli.depth], cli.cols);
    let mut state = State::new(primes, cli.cols, shift_table);
    state.target = cli.target;
    state.target_depth = cli.target_depth;
    state.checkpoint_interval = cli.checkpoint_interval;
    let search_config = state.config(cli.depth);
    let progress_bar = ProgressBar::new_spinner();
    progress_bar.set_style(
        ProgressStyle::with_template("{spinner:.cyan} {msg}")?
            .tick_strings(&["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]),
    );
    progress_bar.enable_steady_tick(std::time::Duration::from_millis(100));
    state.set_progress_bar(progress_bar);

    // 探索中にチェックポイントを書き出すため、他の出力より先に output_dir を用意する
    std::fs::create_dir_all(&cli.output_dir)?;
    let shift_path = cli.output_dir.join("HLSearch.rocksdb");
    let checkpoint_path = cli.output_dir.join(CHECKPOINT_FILENAME);
    let legacy_backup_path = cli.output_dir.join("checkpoint.bak");
    if !checkpoint_path.exists() && legacy_backup_path.exists() {
        state.migrate_legacy_checkpoint(&legacy_backup_path, &checkpoint_path)?;
        std::fs::remove_file(&legacy_backup_path)?;
        info!("旧形式のチェックポイントを JSON に移行しました");
    }
    let resume_path = checkpoint_path
        .exists()
        .then_some(checkpoint_path.as_path());
    state.set_shift_path_store(&shift_path, cli.depth, resume_path.is_none())?;
    if let Some(cut_depth) = cli.cut {
        if resume_path.is_some() {
            return Err("--cut はチェックポイント再開中には指定できません".into());
        }
        let removed = state.cut_leaf_nodes(cut_depth)?;
        info!(
            "DBの depth={} で子ノードのないノードを{}件削除しました",
            cut_depth, removed
        );
    }
    state.set_stream_results(true);
    let stored_depth_paths = state.load_stored_depth_paths(cli.depth)?;
    if !stored_depth_paths.is_empty() {
        info!(
            "DBに保存済みの depth={} のパスを{}件検出しました。先頭{}件を表示します",
            cli.depth,
            stored_depth_paths.len(),
            stored_depth_paths.len().min(30)
        );
        for path in stored_depth_paths.iter().take(30) {
            info!("DB保存パス: {:?}", path);
        }
    }

    let completed = match cli.mode {
        SearchMode::Sequential => state.search_with_checkpoint_interruptible(
            cli.depth,
            Some(&checkpoint_path),
            resume_path,
            &interrupted,
        )?,
        SearchMode::Parallel => {
            let (result, completed) = state.search_parallel_interruptible(
                cli.depth,
                Some(&checkpoint_path),
                resume_path,
                &interrupted,
            )?;
            state.max_score = result.max_score;
            state.results = result.results;
            state.shifts = result.shifts;
            state.target_count = result.target_count;
            state.target_shifts = result.target_shifts;
            state.node_count = result.node_count;
            completed
        }
    };

    if !completed {
        state.finish_progress(false);
        info!(
            "中断要求を受信したためチェックポイントを保存しました: {}",
            checkpoint_path.display()
        );
        return Ok(());
    }

    state.load_persisted_results()?;

    if checkpoint_path.exists() {
        std::fs::remove_file(&checkpoint_path)?;
        info!(
            "探索完了のためチェックポイントを削除: {}",
            checkpoint_path.display()
        );
    }

    state.finish_progress(true);
    let elapsed = start_time.elapsed();
    info!("探索時間: {:?}", elapsed);
    info!("最大値: {}", state.max_score);
    info!("該当件数: {}", state.results);
    info!("ターゲット一致件数: {}", state.target_count);

    info!(
        "シフトパスRocksDB出力ディレクトリ: {}",
        shift_path.display()
    );

    let result_path = with_timestamp(&cli.output_dir.join("result.json"), cli.depth);
    let result_file = File::create(&result_path)?;
    let mut result_writer = BufWriter::new(result_file);
    info!("探索結果出力ファイル: {}", result_path.display());

    let output = OutputFile {
        config: OutputConfig {
            mode: match cli.mode {
                SearchMode::Sequential => "sequential",
                SearchMode::Parallel => "parallel",
            },
            settings: search_config,
            elapsed: format!("{elapsed:?}"),
        },
        result: SearchResult {
            max_score: state.max_score,
            results: state.results,
            shifts: state.shifts,
            target_count: state.target_count,
            target_shifts: state.target_shifts,
            node_count: state.node_count,
        },
    };
    serde_json::to_writer_pretty(&mut result_writer, &output)?;
    writeln!(result_writer)?;

    info!("HLSearch 終了");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cli() -> Cli {
        Cli {
            depth: 1,
            cut: None,
            mode: SearchMode::Sequential,
            output_dir: PathBuf::from("."),
            cols: DEFAULT_COLS,
            target: DEFAULT_TARGET,
            target_depth: 3,
            checkpoint_interval: DEFAULT_CHECKPOINT_INTERVAL,
        }
    }

    #[test]
    fn cli_validation_accepts_valid_configuration() {
        assert!(test_cli().validate(3).is_ok());
    }

    #[test]
    fn cli_validation_rejects_invalid_configuration() {
        let mut cli = test_cli();
        cli.depth = 0;
        assert!(cli.validate(3).is_err());
        cli = test_cli();
        cli.checkpoint_interval = 0;
        assert!(cli.validate(3).is_err());
        cli = test_cli();
        cli.cut = Some(2);
        assert!(cli.validate(1).is_err());
    }

    #[test]
    fn cli_accepts_configurable_search_settings() {
        let cli = Cli::try_parse_from([
            "hlsearch",
            "--cols",
            "100",
            "--target",
            "10",
            "--target-depth",
            "3",
        ])
        .unwrap();
        assert_eq!(cli.cols, 100);
        assert_eq!(cli.target, 10);
        assert_eq!(cli.target_depth, 3);
    }

    #[test]
    fn cli_accepts_cut_depth() {
        let cli = Cli::try_parse_from(["hlsearch", "--depth", "8", "--cut", "3"]).unwrap();
        assert_eq!(cli.cut, Some(3));
    }

    #[test]
    fn cli_validation_accepts_depth_equal_to_available_primes() {
        let mut cli = test_cli();
        cli.depth = 3;
        assert!(cli.validate(3).is_ok());
    }

    #[test]
    fn cli_validation_rejects_depth_above_available_primes() {
        let mut cli = test_cli();
        cli.depth = 4;
        assert_eq!(
            cli.validate(3).unwrap_err(),
            "depth (4) cannot exceed available primes (3)"
        );
    }

    #[test]
    fn output_result_serializes_best_score_shifts() {
        let json = serde_json::to_value(SearchResult {
            max_score: 447,
            results: 1,
            shifts: vec![vec![1, 1, 4]],
            target_count: 0,
            target_shifts: Vec::new(),
            node_count: 0,
        })
        .unwrap();

        assert_eq!(json["shifts"], serde_json::json!([[1, 1, 4]]));
    }
}
