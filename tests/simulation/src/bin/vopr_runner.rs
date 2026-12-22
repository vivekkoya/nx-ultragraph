use std::env;
use std::process::ExitCode;
use hyper_dst::whopper::{run_whopper_seed, WhopperMode};

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let mut mode = WhopperMode::Fast;
    let mut seeds = 100u64;
    let mut start_seed = 1u64;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" if i + 1 < args.len() => {
                mode = match args[i + 1].to_ascii_lowercase().as_str() {
                    "fast" => WhopperMode::Fast,
                    "chaos" => WhopperMode::Chaos,
                    "scale-growth" | "scalegrowth" => WhopperMode::ScaleGrowth,
                    other => {
                        eprintln!("Unknown mode: {other}");
                        return ExitCode::FAILURE;
                    }
                };
                i += 2;
            }
            "--seeds" if i + 1 < args.len() => {
                seeds = args[i + 1].parse().expect("valid seed count");
                i += 2;
            }
            "--start-seed" if i + 1 < args.len() => {
                start_seed = args[i + 1].parse().expect("valid start seed");
                i += 2;
            }
            _ => i += 1,
        }
    }

    let mut total_faults = 0u64;
    let mut total_crashes = 0u64;
    let mut total_compactions = 0u64;

    for seed in start_seed..start_seed + seeds {
        match run_whopper_seed(seed, mode) {
            Ok(rep) => {
                total_faults += rep.faults_injected;
                total_crashes += rep.crashes_recovered;
                total_compactions += rep.compactions_completed;
            }
            Err(err) => {
                eprintln!("[VOPR FAILURE] seed={seed} mode={mode:?}: {err}");
                eprintln!("Reproduce deterministically with: --mode {mode:?} --start-seed {seed} --seeds 1");
                return ExitCode::FAILURE;
            }
        }
    }

    println!(
        "[VOPR PASS] seeds={seeds} mode={mode:?} compactions={total_compactions} crashes_recovered={total_crashes} faults_injected={total_faults}"
    );
    ExitCode::SUCCESS
}
