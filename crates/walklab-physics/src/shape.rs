use walklab_core::Vec2;

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Shape {
    Box { half_extents: Vec2 },
}
