use crate::{
    math::{Aabb, Triangle},
    scene::Face,
};

pub enum BvhNode {
    Inner {
        left: Box<Self>,
        right: Box<Self>,
        bounds: Aabb,
    },
    Leaf {
        faces: Vec<Face>,
        bounds: Aabb,
    },
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuBvhNode {
    pub aabb_min: [f32; 3],
    pub left_first: u32, // Inner: right child index | Leaf: start index in faces buffer
    pub aabb_max: [f32; 3],
    pub tri_count: u32, // Inner: 0 | Leaf: number of faces
}

impl BvhNode {
    const MAX_FACES_PER_LEAF: usize = 4;
    const BINS_COUNT: usize = 32;

    pub fn bounds(&self) -> Aabb {
        match self {
            Self::Inner { bounds, .. } | Self::Leaf { bounds, .. } => *bounds,
        }
    }

    pub fn build(mut faces: Vec<Face>) -> Self {
        Self::build_slice(&mut faces)
    }

    pub fn build_slice(faces: &mut [Face]) -> Self {
        let bounds = faces.iter().fold(Aabb::default(), |bounds, face| {
            bounds.merge(Triangle(face.triangle).aabb())
        });

        // Small enough to be a leaf
        if faces.len() <= Self::MAX_FACES_PER_LEAF {
            return Self::Leaf {
                faces: faces.to_vec(),
                bounds,
            };
        }

        // Bound over the centers of the triangles
        let centers_bounds = faces.iter().fold(Aabb::default(), |bounds, face| {
            bounds.merge(Aabb::from_point(Triangle(face.triangle).center()))
        });

        // Find in which axis is the box the biggest
        let range = centers_bounds.max - centers_bounds.min;
        // Collapse very small range into a leaf node
        if range.length() < 1e-6 {
            return Self::Leaf {
                faces: faces.to_vec(),
                bounds,
            };
        }

        let axes = [
            (Axis::X, range.x, centers_bounds.min.x),
            (Axis::Y, range.y, centers_bounds.min.y),
            (Axis::Z, range.z, centers_bounds.min.z),
        ];

        let mut best_cost = f32::MAX;
        let mut best_axis = Axis::X;
        let mut best_split_pos = 0.0;

        for (axis, axis_len, axis_start) in axes {
            if axis_len < 1e-6 {
                continue;
            }

            let mut bins = [Bin::default(); Self::BINS_COUNT];
            let bin_width = axis_len / Self::BINS_COUNT as f32;

            for face in faces.iter() {
                let triangle = Triangle(face.triangle);
                let center = triangle.center();
                let pos = match axis {
                    Axis::X => center.x,
                    Axis::Y => center.y,
                    Axis::Z => center.z,
                };
                let bin_idx = (((pos - axis_start) / bin_width).floor() as usize)
                    .clamp(0, Self::BINS_COUNT - 1);
                bins[bin_idx].add(triangle);
            }

            let mut left = [(0, 0.0); Self::BINS_COUNT - 1];
            let mut right = [(0, 0.0); Self::BINS_COUNT - 1];

            let mut left_box = Aabb::default();
            let mut left_count = 0;
            for i in 0..Self::BINS_COUNT - 1 {
                left_count += bins[i].count;
                if bins[i].count > 0 {
                    left_box = left_box.merge(bins[i].aabb);
                }
                left[i] = (
                    left_count,
                    if left_count > 0 {
                        left_box.surface_area()
                    } else {
                        0.0
                    },
                );
            }

            let mut right_box = Aabb::default();
            let mut right_count = 0;
            for i in (0..Self::BINS_COUNT - 1).rev() {
                right_count += bins[i + 1].count;
                if bins[i + 1].count > 0 {
                    right_box = right_box.merge(bins[i + 1].aabb);
                }
                right[i] = (
                    right_count,
                    if right_count > 0 {
                        right_box.surface_area()
                    } else {
                        0.0
                    },
                );
            }

            for i in 0..Self::BINS_COUNT - 1 {
                let cost = left[i].0 as f32 * left[i].1 + right[i].0 as f32 * right[i].1;
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_pos = axis_start + (i + 1) as f32 * bin_width;
                }
            }
        }

        let leaf_cost = faces.len() as f32 * bounds.surface_area();
        if best_cost >= leaf_cost {
            return Self::Leaf {
                faces: faces.to_vec(),
                bounds,
            };
        }

        // Partition slice in-place
        let mut mid = 0;
        for i in 0..faces.len() {
            let center = Triangle(faces[i].triangle).center();
            let pos = match best_axis {
                Axis::X => center.x,
                Axis::Y => center.y,
                Axis::Z => center.z,
            };
            if pos < best_split_pos {
                faces.swap(i, mid);
                mid += 1;
            }
        }

        if mid == 0 || mid == faces.len() {
            return Self::Leaf {
                faces: faces.to_vec(),
                bounds,
            };
        }

        let (left_slice, right_slice) = faces.split_at_mut(mid);
        let left = Box::new(Self::build_slice(left_slice));
        let right = Box::new(Self::build_slice(right_slice));

        Self::Inner {
            left,
            right,
            bounds,
        }
    }

    /// Flattens the pointer-based BVH into GPU-ready arrays
    pub fn flatten(self) -> (Vec<GpuBvhNode>, Vec<Face>) {
        let mut nodes = Vec::new();
        let mut ordered_faces = Vec::new();
        self.flatten_recursive(&mut nodes, &mut ordered_faces);

        (nodes, ordered_faces)
    }

    fn flatten_recursive(self, nodes: &mut Vec<GpuBvhNode>, ordered_faces: &mut Vec<Face>) {
        match self {
            BvhNode::Leaf { faces, bounds } => {
                let first_face = ordered_faces.len() as u32;
                let tri_count = faces.len() as u32;

                ordered_faces.extend_from_slice(&faces);

                nodes.push(GpuBvhNode {
                    aabb_min: [bounds.min.x, bounds.min.y, bounds.min.z],
                    left_first: first_face,
                    aabb_max: [bounds.max.x, bounds.max.y, bounds.max.z],
                    tri_count,
                });
            }
            BvhNode::Inner {
                left,
                right,
                bounds,
            } => {
                let node_idx = nodes.len();
                // Placeholder; `left_first` will be patched once the right child index is known
                nodes.push(GpuBvhNode {
                    aabb_min: [bounds.min.x, bounds.min.y, bounds.min.z],
                    left_first: 0,
                    aabb_max: [bounds.max.x, bounds.max.y, bounds.max.z],
                    tri_count: 0,
                });

                // Left child is placed immediately at `node_idx + 1`
                left.flatten_recursive(nodes, ordered_faces);

                // Right child starts right after the entire left subtree
                let right_idx = nodes.len() as u32;
                nodes[node_idx].left_first = right_idx;

                right.flatten_recursive(nodes, ordered_faces);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Axis {
    X,
    Y,
    Z,
}

#[derive(Copy, Clone, Debug, Default)]
struct Bin {
    aabb: Aabb,
    count: usize,
}

impl Bin {
    pub fn add(&mut self, triangle: Triangle) {
        self.aabb = self.aabb.merge(triangle.aabb());
        self.count += 1;
    }
}
