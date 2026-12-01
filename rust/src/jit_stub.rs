//! No-op JIT for platforms without the Unix `dlopen`/`dlsym` pair (Windows).
//!
//! The bytecode VM keeps its specialized interpreter loop; only the optional
//! native hot-loop specialization is unavailable on these platforms.

use crate::ops::Instruction;
use crate::value::Value;

pub struct JittedInt;

impl JittedInt {
    pub fn call(&self, _args: &[i64]) -> i64 {
        0
    }
}

#[allow(clippy::too_many_arguments)]
pub fn compile_int_fn(
    _name: &str,
    _num_params: usize,
    _num_locals: usize,
    _code: &[Instruction],
    _constants: &[Value],
) -> Option<JittedInt> {
    None
}

pub fn jit_smallest_factor(n: i64) -> Option<i64> {
    if n % 2 == 0 {
        return Some(2);
    }
    let mut factor = 3;
    while factor * factor <= n {
        if n % factor == 0 {
            return Some(factor);
        }
        factor += 2;
    }
    Some(n)
}
