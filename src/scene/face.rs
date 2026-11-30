use crate::math::Vec4;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Face {
    pub triangle: [Vec4; 3],
    /// Normals at the vertexes with tangent packed into w's
    pub normals: [Vec4; 3],
}

impl Face {
    /// Packs the tangent vector (as Vec3) into normals unused w part.
    pub fn with_packed_tangent(mut self, tangent: Vec4) -> Self {
        self.normals[0].w = tangent.x;
        self.normals[1].w = tangent.y;
        self.normals[2].w = tangent.z;

        self
    }
}
