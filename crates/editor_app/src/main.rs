//! PathGame Editor & Runtime Application entry point (`pathgame_engine`).

use std::process::ExitCode;

use editor_app::app::{
    export_deadspace_example_project, export_example_project, run_headless_screenshot,
    run_studio_app,
};
use editor_app::cli::parse_cli_args;

fn main() -> ExitCode {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();

    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse_cli_args(&raw_args) {
        Ok(parsed) => parsed,
        Err(msg) => {
            eprintln!("{msg}");
            return if raw_args.iter().any(|a| a == "--help" || a == "-h") {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            };
        }
    };

    let result = if let Some(ref example_dir) = args.export_example {
        export_example_project(example_dir)
    } else if let Some(ref ds_dir) = args.export_deadspace {
        export_deadspace_example_project(ds_dir)
    } else if args.screenshot.is_some() {
        run_headless_screenshot(&args)
    } else {
        run_studio_app()
    };

    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("Error: {err}");
            ExitCode::FAILURE
        }
    }
}
