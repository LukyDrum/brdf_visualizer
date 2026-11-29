use std::{fs, io, path::Path};

use crate::scene::{BRDF_LAYERS, BRDF_NPI, BRDF_NPV, BRDF_NTI, BRDF_NTV, BrdfMaterial};

pub const UTIA_BRDF_PLANE_LEN: usize = BRDF_NTI * BRDF_NPI * BRDF_NTV * BRDF_NPV; // 82,944
pub const UTIA_BRDF_LEN: usize = 3 * UTIA_BRDF_PLANE_LEN; // 248,832
const BRDF_NC: usize = BRDF_NTV * BRDF_NPV; // 288

pub struct BrdfLoader;

impl BrdfLoader {
    pub fn load_from_file(path: impl AsRef<Path>) -> io::Result<BrdfMaterial> {
        let bytes = fs::read(path.as_ref())?;
        if bytes.len() != UTIA_BRDF_LEN * 8 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Unexpected BRDF file size",
            ));
        }

        let floats: Vec<f32> = bytes
            .chunks_exact(8)
            .map(|chunk| f64::from_le_bytes(chunk.try_into().unwrap()) as f32)
            .collect();

        let mut texels = vec![[0u16; 4]; BRDF_LAYERS * BRDF_NPI * BRDF_NPV];
        let one_f16 = f32_to_f16(1.0);

        for iti in 0..BRDF_NTI {
            for itv in 0..BRDF_NTV {
                let layer = iti * BRDF_NTV + itv;
                for ipi in 0..BRDF_NPI {
                    for ipv in 0..BRDF_NPV {
                        let src_idx = BRDF_NC * (BRDF_NPI * iti + ipi) + (BRDF_NPV * itv + ipv);
                        let r = floats[src_idx];
                        let g = floats[src_idx + UTIA_BRDF_PLANE_LEN];
                        let b = floats[src_idx + 2 * UTIA_BRDF_PLANE_LEN];

                        let dst_idx = (layer * BRDF_NPI + ipi) * BRDF_NPV + ipv;
                        texels[dst_idx] = [f32_to_f16(r), f32_to_f16(g), f32_to_f16(b), one_f16];
                    }
                }
            }
        }

        Ok(BrdfMaterial::new(texels))
    }
}

fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7bff; // Clamp overflow to max finite f16 to avoid Inf/NaN in filtering
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let shifted = (mant | 0x0080_0000) >> (1 - new_exp + 13);
        return sign | (shifted as u16);
    }

    sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
}
