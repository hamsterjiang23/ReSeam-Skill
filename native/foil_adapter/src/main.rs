//! Keep Foil's original f64 coordinates and face-corner indices, including on
//! meshes with intentionally duplicated positions. The upstream CLI rounds OBJ.
use foil_core::{mesh::parse_obj_str, unwrap_and_pack, UnwrapConfig};
use std::{env, fs, io::BufWriter, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args_os().skip(1);
    let input = args.next().ok_or("missing input.obj")?;
    let settings = args.next().ok_or("missing settings.json")?;
    let out = args.next().ok_or("missing output directory")?;
    let folder = std::path::Path::new(&out);
    let mesh = parse_obj_str(&fs::read_to_string(input)?)?;
    let config: UnwrapConfig = serde_json::from_slice(&fs::read(settings)?)?;
    let start = Instant::now();
    let (result, mut stats) = unwrap_and_pack(&mesh, &config)?;
    stats.runtime_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut buffer = BufWriter::new(fs::File::create(folder.join("raw.json"))?);
    serde_json::to_writer(&mut buffer, &result)?;
    std::io::Write::flush(&mut buffer)?;
    fs::write(folder.join("stats.json"), serde_json::to_vec_pretty(&stats)?)?;
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        if let Some(peak) = status.lines().find(|line| line.starts_with("VmHWM:")) {
            fs::write(folder.join("peak-rss.txt"), peak)?;
        }
    }
    Ok(())
}
