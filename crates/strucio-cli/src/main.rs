#[cfg(target_env = "musl")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use strucio_async::ExportJob;
use strucio_core::formats::poscar;
use strucio_core::{
    AseTrajReader, Compression, ExportOptions, ExtXyzReader, FormatKind, Frame, FrameBatchF32,
    FrameSelection, Result, StrucioError, TempAtomicFile, cell_volume, detect_format,
    is_legacy_pickle_traj, symbol_for_number,
};
use strucio_wire::{
    Cwb1Meta, PositionCodec, encode_cwb1, encode_cws_chunk, encode_cws_done, encode_cws_header,
};

#[derive(Debug, Parser)]
#[command(
    name = "strucio",
    version,
    about = "High-performance chemical structure parser, slicer, async converter, and wire encoder"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Inspect file format, frame count, scan health, and frame-0 topology.
    Info {
        input: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Extract per-frame energy (and fmax when present).
    Energies {
        input: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Asynchronously convert or filter structures into another format.
    Convert {
        input: PathBuf,
        output: PathBuf,
        #[arg(long)]
        format: Option<String>,
        #[arg(long, default_value = "all", allow_hyphen_values = true)]
        select: String,
        #[arg(long, default_value = "none")]
        compress: String,
        #[arg(long, default_value_t = 3, allow_hyphen_values = true)]
        zstd_level: i32,
        #[arg(long, default_value_t = 0)]
        workers: usize,
        #[arg(long, allow_hyphen_values = true)]
        energy_max: Option<f64>,
        #[arg(long, allow_hyphen_values = true)]
        fmax_max: Option<f64>,
        #[arg(long)]
        direct: bool,
        #[arg(long)]
        no_atomic: bool,
        #[arg(long)]
        json: bool,
    },
    /// Slice selected frames into a new trajectory file.
    Slice {
        input: PathBuf,
        output: PathBuf,
        #[arg(long, allow_hyphen_values = true)]
        frames: String,
        #[arg(long)]
        format: Option<String>,
        #[arg(long, default_value = "none")]
        compress: String,
        #[arg(long, default_value_t = 3, allow_hyphen_values = true)]
        zstd_level: i32,
        #[arg(long, default_value_t = 0)]
        workers: usize,
        #[arg(long)]
        json: bool,
    },
    /// Encode a fixed-topology trajectory into ChemSSH CWB1 or streaming CWS1 bytes.
    DumpWire {
        input: PathBuf,
        output: PathBuf,
        #[arg(long, default_value = "raw")]
        codec: String,
        #[arg(long, default_value = "all", allow_hyphen_values = true)]
        select: String,
        #[arg(long)]
        stream: bool,
        #[arg(long, default_value_t = 64)]
        chunk_size: usize,
        #[arg(long)]
        no_atomic: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            if let Some(fb) = err.fallback() {
                eprintln!("hint: fallback reader available via '{fb}'");
            }
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Commands::Info { input, json } => cmd_info(&input, json),
        Commands::Energies { input, json } => cmd_energies(&input, json),
        Commands::Convert {
            input,
            output,
            format,
            select,
            compress,
            zstd_level,
            workers,
            energy_max,
            fmax_max,
            direct,
            no_atomic,
            json,
        } => {
            let selection = parse_selection(&select)?;
            let compression = parse_compression(&compress, zstd_level)?;
            let out_fmt = resolve_output_format(&output, format.as_deref())?;
            let mut opts = ExportOptions::new(out_fmt);
            opts.selection = selection;
            opts.compression = compression;
            opts.workers = workers;
            opts.energy_max = energy_max;
            opts.fmax_max = fmax_max;
            opts.poscar_direct = direct;
            opts.atomic = !no_atomic;
            let res = ExportJob::from_file(&input, &output, opts)?.wait()?;
            print_export_result(&res, json);
            Ok(())
        }
        Commands::Slice {
            input,
            output,
            frames,
            format,
            compress,
            zstd_level,
            workers,
            json,
        } => {
            let selection = parse_selection(&frames)?;
            let compression = parse_compression(&compress, zstd_level)?;
            let out_fmt = resolve_output_format(&output, format.as_deref())?;
            let mut opts = ExportOptions::new(out_fmt);
            opts.selection = selection;
            opts.compression = compression;
            opts.workers = workers;
            let res = ExportJob::from_file(&input, &output, opts)?.wait()?;
            print_export_result(&res, json);
            Ok(())
        }
        Commands::DumpWire {
            input,
            output,
            codec,
            select,
            stream,
            chunk_size,
            no_atomic,
        } => cmd_dump_wire(&input, &output, &codec, &select, stream, chunk_size, !no_atomic),
    }
}

fn check_supported_input(path: &Path) -> Result<FormatKind> {
    if is_legacy_pickle_traj(path) {
        return Err(StrucioError::unsupported(
            "pickle_traj",
            "legacy pickle .traj files are not parsed in Rust",
            Some("ase"),
        ));
    }
    let fmt = detect_format(path).ok_or_else(|| StrucioError::FormatDetection(path.to_path_buf()))?;
    match fmt {
        FormatKind::ExtXyz | FormatKind::Xyz | FormatKind::Poscar | FormatKind::AseTraj => Ok(fmt),
        other => Err(StrucioError::unsupported(
            other.as_str(),
            "native reader for this format is not yet implemented",
            Some("ase"),
        )),
    }
}

fn cmd_info(path: &Path, json_out: bool) -> Result<()> {
    let fmt = check_supported_input(path)?;
    let (n_frames, scan_completed, file_incomplete, warning_count, first_frame) = match fmt {
        FormatKind::ExtXyz | FormatKind::Xyz => {
            let r = ExtXyzReader::open(path, None)?;
            let rep = r.report();
            let f0 = if r.len() > 0 {
                Some(r.read_frame(0)?)
            } else {
                None
            };
            (r.len(), rep.scan_completed, rep.file_incomplete, rep.warnings.len(), f0)
        }
        FormatKind::AseTraj => {
            let r = AseTrajReader::open(path, None)?;
            let rep = r.report();
            let f0 = if r.len() > 0 {
                Some(r.read_frame(0)?)
            } else {
                None
            };
            (r.len(), rep.scan_completed, rep.file_incomplete, rep.warnings.len(), f0)
        }
        FormatKind::Poscar => {
            let f = poscar::read_path(path)?;
            (1, true, false, 0, Some(f))
        }
        _ => unreachable!(),
    };

    let n_atoms = first_frame.as_ref().map(|f| f.numbers.len());
    let pbc = first_frame.as_ref().map(|f| f.pbc);
    let volume = first_frame
        .as_ref()
        .and_then(|f| f.cell.as_ref())
        .map(cell_volume);
    let symbols: Option<Vec<String>> = first_frame.as_ref().map(|f| {
        f.numbers
            .iter()
            .map(|&z| symbol_for_number(z).to_string())
            .collect()
    });

    if json_out {
        let obj = serde_json::json!({
            "path": path.to_string_lossy(),
            "format": fmt.as_str(),
            "n_frames": n_frames,
            "scan_completed": scan_completed,
            "file_incomplete": file_incomplete,
            "warning_count": warning_count,
            "n_atoms": n_atoms,
            "pbc": pbc,
            "volume": volume,
            "symbols": symbols,
        });
        println!("{}", serde_json::to_string_pretty(&obj).unwrap());
    } else {
        println!("path: {}", path.display());
        println!("format: {}", fmt.as_str());
        println!("frames: {n_frames}");
        println!("scan_completed: {scan_completed}");
        println!("file_incomplete: {file_incomplete}");
        if warning_count > 0 {
            println!("warnings: {warning_count}");
        }
        if let Some(na) = n_atoms {
            println!("n_atoms: {na}");
        }
        if let Some(v) = volume {
            println!("volume: {v:.6}");
        }
    }
    Ok(())
}

fn cmd_energies(path: &Path, json_out: bool) -> Result<()> {
    let fmt = check_supported_input(path)?;
    let (energies, fmaxes): (Vec<Option<f64>>, Vec<Option<f64>>) = match fmt {
        FormatKind::ExtXyz | FormatKind::Xyz => {
            let r = ExtXyzReader::open(path, None)?;
            let mut es = Vec::with_capacity(r.len());
            let mut fs = Vec::with_capacity(r.len());
            for i in 0..r.len() {
                let f = r.read_frame(i as i64)?;
                es.push(f.energy);
                fs.push(f.fmax(true));
            }
            (es, fs)
        }
        FormatKind::AseTraj => {
            let r = AseTrajReader::open(path, None)?;
            let es = r.energies(None)?;
            let fs = r.fmax_all(true, None)?;
            (es, fs)
        }
        FormatKind::Poscar => {
            let f = poscar::read_path(path)?;
            (vec![f.energy], vec![f.fmax(true)])
        }
        _ => unreachable!(),
    };

    if json_out {
        let rows: Vec<_> = energies
            .iter()
            .zip(fmaxes.iter())
            .enumerate()
            .map(|(i, (e, fm))| serde_json::json!({ "index": i, "energy": e, "fmax": fm }))
            .collect();
        println!("{}", serde_json::to_string_pretty(&rows).unwrap());
    } else {
        for (i, (e, fm)) in energies.iter().zip(fmaxes.iter()).enumerate() {
            let e_str = e.map(|v| format!("{v:.8}")).unwrap_or_else(|| "None".to_string());
            let f_str = fm.map(|v| format!("{v:.8}")).unwrap_or_else(|| "None".to_string());
            println!("{i}\t{e_str}\t{f_str}");
        }
    }
    Ok(())
}

fn read_selected_frames(path: &Path, selection: &FrameSelection) -> Result<(FormatKind, usize, Vec<usize>, Vec<Frame>)> {
    let fmt = check_supported_input(path)?;
    match fmt {
        FormatKind::ExtXyz | FormatKind::Xyz => {
            let r = ExtXyzReader::open(path, None)?;
            let total = r.len();
            let indices = selection.resolve(total)?;
            let mut frames = Vec::with_capacity(indices.len());
            for &idx in &indices {
                frames.push(r.read_frame(idx as i64)?);
            }
            Ok((fmt, total, indices, frames))
        }
        FormatKind::AseTraj => {
            let r = AseTrajReader::open(path, None)?;
            let total = r.len();
            let indices = selection.resolve(total)?;
            let mut frames = Vec::with_capacity(indices.len());
            for &idx in &indices {
                frames.push(r.read_frame(idx as i64)?);
            }
            Ok((fmt, total, indices, frames))
        }
        FormatKind::Poscar => {
            let indices = selection.resolve(1)?;
            let base = poscar::read_path(path)?;
            let frames = indices.iter().map(|_| base.clone()).collect();
            Ok((fmt, 1, indices, frames))
        }
        _ => unreachable!(),
    }
}

fn cmd_dump_wire(
    input: &Path,
    output: &Path,
    codec_str: &str,
    select: &str,
    stream: bool,
    chunk_size: usize,
    atomic: bool,
) -> Result<()> {
    let codec = PositionCodec::parse_name(codec_str).ok_or_else(|| {
        StrucioError::InvalidData(format!("unknown wire codec '{codec_str}' (expected raw or qdelta16)"))
    })?;
    let selection = parse_selection(select)?;
    let (fmt, total, indices, frames) = read_selected_frames(input, &selection)?;
    if frames.is_empty() {
        return Err(StrucioError::InvalidData(
            "wire dump requires at least 1 selected frame".to_string(),
        ));
    }
    let name = input
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let path_str = input.to_string_lossy();

    let mut temp = if atomic {
        Some(TempAtomicFile::create(output)?)
    } else {
        None
    };
    let file = if let Some(ref mut t) = temp {
        t.take_file()
    } else {
        File::create(output).map_err(|e| StrucioError::io(output, e))?
    };
    let mut bw = BufWriter::new(file);

    if stream {
        let cs = chunk_size.max(1);
        bw.write_all(&encode_cws_header())
            .map_err(|e| StrucioError::io(output, e))?;
        let mut offset = 0usize;
        while offset < frames.len() {
            let end = (offset + cs).min(frames.len());
            let batch = FrameBatchF32::from_frames(&frames[offset..end])?;
            let fi: Vec<i32> = indices[offset..end]
                .iter()
                .map(|&idx| {
                    i32::try_from(idx).map_err(|_| {
                        StrucioError::InvalidData(format!("frame index {idx} overflows i32"))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let meta = Cwb1Meta {
                start: indices[offset],
                n_frames_total: total,
                path: &path_str,
                name: &name,
                format: fmt.as_str(),
                frame_indices: Some(&fi),
            };
            let payload = encode_cwb1(&batch, &meta, codec)?;
            bw.write_all(&encode_cws_chunk(&payload)?)
                .map_err(|e| StrucioError::io(output, e))?;
            offset = end;
        }
        bw.write_all(&encode_cws_done(total)?)
            .map_err(|e| StrucioError::io(output, e))?;
    } else {
        let batch = FrameBatchF32::from_frames(&frames)?;
        let fi: Vec<i32> = indices
            .iter()
            .map(|&idx| {
                i32::try_from(idx).map_err(|_| {
                    StrucioError::InvalidData(format!("frame index {idx} overflows i32"))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let meta = Cwb1Meta {
            start: indices[0],
            n_frames_total: total,
            path: &path_str,
            name: &name,
            format: fmt.as_str(),
            frame_indices: Some(&fi),
        };
        let payload = encode_cwb1(&batch, &meta, codec)?;
        bw.write_all(&payload)
            .map_err(|e| StrucioError::io(output, e))?;
    }
    bw.flush().map_err(|e| StrucioError::io(output, e))?;
    if let Some(mut t) = temp {
        let file = bw
            .into_inner()
            .map_err(|e| StrucioError::io(output, e.into_error()))?;
        t.restore_file(file);
        t.commit()?;
    }
    Ok(())
}

fn parse_compression(spec: &str, zstd_level: i32) -> Result<Compression> {
    match spec.trim().to_ascii_lowercase().as_str() {
        "none" | "raw" | "" => Ok(Compression::None),
        "gzip" | "gz" => Ok(Compression::Gzip),
        "zstd" | "zst" => Ok(Compression::Zstd(zstd_level)),
        other => Err(StrucioError::InvalidData(format!(
            "unknown compression '{other}' (expected none, gzip, or zstd)"
        ))),
    }
}

fn resolve_output_format(output: &Path, explicit: Option<&str>) -> Result<FormatKind> {
    if let Some(name) = explicit {
        return FormatKind::parse_name(name).ok_or_else(|| {
            StrucioError::InvalidData(format!("unknown output format '{name}'"))
        });
    }
    detect_format(output).ok_or_else(|| {
        StrucioError::InvalidData(format!(
            "cannot infer output format from '{}' — pass --format",
            output.display()
        ))
    })
}

fn parse_selection(spec: &str) -> Result<FrameSelection> {
    let s = spec.trim();
    if s.is_empty() || s.eq_ignore_ascii_case("all") || s == ":" {
        return Ok(FrameSelection::All);
    }
    if s.contains(',') {
        let mut out = Vec::new();
        for tok in s.split(',') {
            let v = tok
                .trim()
                .parse::<i64>()
                .map_err(|_| StrucioError::InvalidData(format!("invalid frame index '{tok}'")))?;
            out.push(v);
        }
        return Ok(FrameSelection::Indices(out));
    }
    if s.contains(':') {
        let parts: Vec<&str> = s.split(':').collect();
        if parts.len() > 3 {
            return Err(StrucioError::InvalidData(format!(
                "invalid slice syntax '{s}'"
            )));
        }
        let parse_opt = |p: &str| -> Result<Option<i64>> {
            let t = p.trim();
            if t.is_empty() {
                Ok(None)
            } else {
                t.parse::<i64>()
                    .map(Some)
                    .map_err(|_| StrucioError::InvalidData(format!("invalid slice value '{t}'")))
            }
        };
        let start = parse_opt(parts[0])?;
        let stop = parse_opt(parts[1])?;
        let step = if parts.len() == 3 {
            parse_opt(parts[2])?.unwrap_or(1)
        } else {
            1
        };
        if step == 0 {
            return Err(StrucioError::InvalidData("slice step cannot be 0".to_string()));
        }
        return Ok(FrameSelection::Range { start, stop, step });
    }
    let idx = s
        .parse::<i64>()
        .map_err(|_| StrucioError::InvalidData(format!("invalid frame selection '{s}'")))?;
    Ok(FrameSelection::Single(idx))
}

fn print_export_result(res: &strucio_async::ExportResult, json_out: bool) {
    if json_out {
        let obj = serde_json::json!({
            "output_path": res.output_path.to_string_lossy(),
            "frames_written": res.frames_written,
            "bytes_written": res.bytes_written,
            "elapsed_ms": res.elapsed.as_secs_f64() * 1000.0,
        });
        println!("{}", serde_json::to_string_pretty(&obj).unwrap());
    } else {
        println!(
            "wrote {} frame(s), {} byte(s) -> {} ({:.2} ms)",
            res.frames_written,
            res.bytes_written,
            res.output_path.display(),
            res.elapsed.as_secs_f64() * 1000.0
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_parser_handles_all_forms() {
        assert_eq!(parse_selection("all").unwrap(), FrameSelection::All);
        assert_eq!(parse_selection(":").unwrap(), FrameSelection::All);
        assert_eq!(parse_selection("-1").unwrap(), FrameSelection::Single(-1));
        assert_eq!(
            parse_selection("0,2,-1").unwrap(),
            FrameSelection::Indices(vec![0, 2, -1])
        );
        assert_eq!(
            parse_selection("1:10:2").unwrap(),
            FrameSelection::Range {
                start: Some(1),
                stop: Some(10),
                step: 2
            }
        );
        assert_eq!(
            parse_selection("::5").unwrap(),
            FrameSelection::Range {
                start: None,
                stop: None,
                step: 5
            }
        );
        assert!(parse_selection("0:5:0").is_err());
        assert!(parse_selection("1:2:3:4").is_err());
    }
}
