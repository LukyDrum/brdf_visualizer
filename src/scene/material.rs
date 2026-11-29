pub const UNNAMED_MATERIAL: &str = "unnamed";

pub const BRDF_NTI: usize = 6;
pub const BRDF_NTV: usize = 6;
pub const BRDF_NPI: usize = 48;
pub const BRDF_NPV: usize = 48;
pub const BRDF_LAYERS: usize = BRDF_NTI * BRDF_NTV;

#[derive(Clone, Debug)]
pub struct Material {
    /// Name of the material.
    /// It should not contain whitespace.
    pub name: String,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: UNNAMED_MATERIAL.to_owned(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct BrdfMaterial(Vec<[u16; 4]>);

impl BrdfMaterial {
    pub fn new(texels: Vec<[u16; 4]>) -> Self {
        Self(texels)
    }

    pub fn texels(&self) -> &[[u16; 4]] {
        &self.0
    }
}
