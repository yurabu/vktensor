use std::{env, fs, path::PathBuf};

use naga::{ShaderStage, back::spv, front::glsl, valid};

fn main() {
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    for shader in ["linear", "relu", "gaussian", "training"] {
        let path = format!("shaders/{shader}.comp");
        println!("cargo:rerun-if-changed={path}");
        let source = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let options = glsl::Options::from(ShaderStage::Compute);
        let module = glsl::Frontend::default()
            .parse(&options, &source)
            .unwrap_or_else(|e| panic!("{path}: {}", e.emit_to_string(&source)));
        let info = valid::Validator::new(valid::ValidationFlags::all(), valid::Capabilities::all())
            .validate(&module)
            .unwrap_or_else(|e| panic!("{path}: {}", e.emit_to_string(&source)));
        let words = spv::write_vec(&module, &info, &spv::Options::default(), None)
            .unwrap_or_else(|e| panic!("{path}: {e}"));
        let bytes: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        fs::write(out.join(format!("{shader}.spv")), bytes)
            .unwrap_or_else(|e| panic!("{path}: writing SPIR-V: {e}"));
    }
}
