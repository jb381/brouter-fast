//! Flat evaluation bytecode and conservative profile cost bounds.

use brouter_expressions::{CompiledContext, LookupTable, ast::Expr};

#[derive(Debug, Clone, Copy)]
enum Instr {
    Number(f32),
    Variable(u32),
    Foreign(u32),
    NumericLookup(u32),
    LookupOne(u32, i32),
    LookupTwo(u32, i32, i32),
    LookupMany(u32, u32, u32),
    Store(u32),
    StoreKeep(u32),
    Pop,
    Not,
    Bool,
    Binary(Binary),
    JumpIfTrue(u32),
    JumpIfFalse(u32),
    Jump(u32),
}

#[derive(Debug, Clone, Copy)]
enum Binary {
    Xor,
    Add,
    Sub,
    Mul,
    Div,
    Max,
    Min,
    Eq,
    Gt,
    Lt,
}

impl Binary {
    #[inline]
    fn eval(self, lhs: f32, rhs: f32) -> f32 {
        match self {
            Self::Xor => bool_float((lhs != 0.0) ^ (rhs != 0.0)),
            Self::Add => lhs + rhs,
            Self::Sub => lhs - rhs,
            Self::Mul => lhs * rhs,
            Self::Div => {
                if rhs == 0.0 {
                    f32::INFINITY
                } else {
                    lhs / rhs
                }
            }
            Self::Max => {
                if lhs > rhs {
                    lhs
                } else {
                    rhs
                }
            }
            Self::Min => {
                if lhs < rhs {
                    lhs
                } else {
                    rhs
                }
            }
            Self::Eq => bool_float(lhs == rhs),
            Self::Gt => bool_float(lhs > rhs),
            Self::Lt => bool_float(lhs < rhs),
        }
    }
}

#[inline]
fn bool_float(value: bool) -> f32 {
    u8::from(value) as f32
}

fn operand(index: usize) -> u32 {
    u32::try_from(index).expect("profile bytecode operand exceeds u32")
}

/// Immutable bytecode for one compiled way or node context.
#[derive(Debug)]
pub struct BytecodeProgram {
    instructions: Vec<Instr>,
    lookup_values: Vec<i32>,
    stack_len: usize,
    vars_len: usize,
    initial_globals: Vec<f32>,
    output_var_indices: Vec<Option<usize>>,
    pub uses_foreign_vars: bool,
    /// Sorted, distinct output indices referenced by foreign loads.
    pub used_foreign_indices: Vec<usize>,
}

impl BytecodeProgram {
    pub fn compile(ctx: &CompiledContext) -> Self {
        let mut program = Self {
            instructions: Vec::with_capacity(ctx.expression_node_count),
            lookup_values: Vec::new(),
            stack_len: 0,
            vars_len: ctx.total_vars,
            initial_globals: ctx.initial_global_vars.clone(),
            output_var_indices: ctx.output_var_indices.clone(),
            uses_foreign_vars: false,
            used_foreign_indices: Vec::new(),
        };
        for expr in &ctx.expressions {
            if let Expr::Assign { var_idx, value } = expr {
                program.lower(value, 0);
                program.instructions.push(Instr::Store(operand(*var_idx)));
            } else {
                program.lower(expr, 0);
                program.instructions.push(Instr::Pop);
            }
        }
        program.used_foreign_indices.sort_unstable();
        program.used_foreign_indices.dedup();
        program.uses_foreign_vars = !program.used_foreign_indices.is_empty();
        program
    }

    fn patch_jump(&mut self, at: usize) {
        let offset = operand(self.instructions.len() - at - 1);
        match &mut self.instructions[at] {
            Instr::JumpIfTrue(target) | Instr::JumpIfFalse(target) | Instr::Jump(target) => {
                *target = offset;
            }
            _ => unreachable!("only jumps can be patched"),
        }
    }

    fn lower(&mut self, expr: &Expr, depth: usize) {
        self.stack_len = self.stack_len.max(depth + 1);
        let instr = match expr {
            Expr::Or(a, b) | Expr::And(a, b) => {
                let or = matches!(expr, Expr::Or(..));
                self.lower(a, depth);
                let short_circuit = self.instructions.len();
                self.instructions.push(if or {
                    Instr::JumpIfTrue(0)
                } else {
                    Instr::JumpIfFalse(0)
                });
                self.lower(b, depth);
                self.instructions.push(Instr::Bool);
                let end = self.instructions.len();
                self.instructions.push(Instr::Jump(0));
                self.patch_jump(short_circuit);
                self.instructions.push(Instr::Number(bool_float(or)));
                self.patch_jump(end);
                return;
            }
            Expr::Switch {
                cond,
                then_br,
                else_br,
            } => {
                self.lower(cond, depth);
                let otherwise = self.instructions.len();
                self.instructions.push(Instr::JumpIfFalse(0));
                self.lower(then_br, depth);
                let end = self.instructions.len();
                self.instructions.push(Instr::Jump(0));
                self.patch_jump(otherwise);
                self.lower(else_br, depth);
                self.patch_jump(end);
                return;
            }
            Expr::Not(value) => {
                self.lower(value, depth);
                Instr::Not
            }
            Expr::Assign { var_idx, value } => {
                self.lower(value, depth);
                Instr::StoreKeep(operand(*var_idx))
            }
            Expr::Lookup {
                name_idx,
                value_indices,
            } => {
                let key = operand(*name_idx);
                match value_indices.as_slice() {
                    [] => Instr::Number(0.0),
                    &[a] => Instr::LookupOne(key, a),
                    &[a, b] => Instr::LookupTwo(key, a, b),
                    values => {
                        let start = operand(self.lookup_values.len());
                        self.lookup_values.extend_from_slice(values);
                        Instr::LookupMany(key, start, operand(self.lookup_values.len()))
                    }
                }
            }
            Expr::Number(value) => Instr::Number(*value),
            Expr::Variable(idx) => Instr::Variable(operand(*idx)),
            Expr::ForeignVariable(idx) => {
                self.used_foreign_indices.push(*idx);
                Instr::Foreign(operand(*idx))
            }
            Expr::VariableGet(Some(key)) => Instr::NumericLookup(operand(*key)),
            Expr::VariableGet(None) => Instr::Number(f32::NAN),
            binary => {
                let (op, lhs, rhs) = binary_expr(binary);
                self.lower(lhs, depth);
                self.lower(rhs, depth + 1);
                Instr::Binary(op)
            }
        };
        self.instructions.push(instr);
    }

    /// Creates initialized variable slots and reusable operand storage.
    pub fn new_vars(&self) -> Vec<f32> {
        let mut vars = vec![0.0; self.vars_len + self.stack_len];
        vars[..self.initial_globals.len()].copy_from_slice(&self.initial_globals);
        vars
    }

    pub fn output_len(&self) -> usize {
        self.output_var_indices.len()
    }

    /// Evaluates into state allocated by [Self::new_vars], preserving mutable variables.
    pub fn evaluate(
        &self,
        vars: &mut [f32],
        lookup_data: &[i32],
        lookups: &LookupTable,
        foreign: Option<&[f32]>,
    ) {
        let (vars, stack) = vars.split_at_mut(self.vars_len);
        let foreign = foreign.unwrap_or_default();
        let mut pc = 0;
        let mut sp = 0;
        while let Some(&instr) = self.instructions.get(pc) {
            pc += 1;
            let value = match instr {
                Instr::Number(value) => value,
                Instr::Variable(idx) => vars[idx as usize],
                Instr::Foreign(idx) => foreign.get(idx as usize).copied().unwrap_or(0.0),
                Instr::NumericLookup(key) => {
                    lookups.lookup_numeric_value(lookup_data, key as usize)
                }
                Instr::LookupOne(key, a) => bool_float(lookup_data[key as usize] == a),
                Instr::LookupTwo(key, a, b) => {
                    let tag = lookup_data[key as usize];
                    bool_float(tag == a || tag == b)
                }
                Instr::LookupMany(key, start, end) => bool_float(
                    self.lookup_values[start as usize..end as usize]
                        .contains(&lookup_data[key as usize]),
                ),
                Instr::Store(idx) => {
                    sp -= 1;
                    vars[idx as usize] = stack[sp];
                    continue;
                }
                Instr::StoreKeep(idx) => {
                    vars[idx as usize] = stack[sp - 1];
                    continue;
                }
                Instr::Pop => {
                    sp -= 1;
                    continue;
                }
                Instr::Not => {
                    stack[sp - 1] = bool_float(stack[sp - 1] == 0.0);
                    continue;
                }
                Instr::Bool => {
                    stack[sp - 1] = bool_float(stack[sp - 1] != 0.0);
                    continue;
                }
                Instr::Binary(op) => {
                    sp -= 1;
                    stack[sp - 1] = op.eval(stack[sp - 1], stack[sp]);
                    continue;
                }
                Instr::JumpIfTrue(offset) => {
                    sp -= 1;
                    if stack[sp] != 0.0 {
                        pc += offset as usize;
                    }
                    continue;
                }
                Instr::JumpIfFalse(offset) => {
                    sp -= 1;
                    if stack[sp] == 0.0 {
                        pc += offset as usize;
                    }
                    continue;
                }
                Instr::Jump(offset) => {
                    pc += offset as usize;
                    continue;
                }
            };
            stack[sp] = value;
            sp += 1;
        }
        debug_assert_eq!(sp, 0);
    }

    pub fn write_outputs(&self, vars: &[f32], outputs: &mut [f32]) {
        debug_assert_eq!(outputs.len(), self.output_len());
        for (out, &idx) in outputs.iter_mut().zip(&self.output_var_indices) {
            *out = idx.map_or(0.0, |idx| vars[idx]);
        }
    }

    pub(super) fn output(&self, vars: &[f32], index: usize, default: f32) -> f32 {
        self.output_var_indices
            .get(index)
            .copied()
            .flatten()
            .map_or(default, |idx| vars[idx])
    }
}

fn binary_expr(expr: &Expr) -> (Binary, &Expr, &Expr) {
    match expr {
        Expr::Xor(a, b) => (Binary::Xor, a, b),
        Expr::Add(a, b) => (Binary::Add, a, b),
        Expr::Sub(a, b) => (Binary::Sub, a, b),
        Expr::Mul(a, b) => (Binary::Mul, a, b),
        Expr::Div(a, b) => (Binary::Div, a, b),
        Expr::Max(a, b) => (Binary::Max, a, b),
        Expr::Min(a, b) => (Binary::Min, a, b),
        Expr::Eq(a, b) => (Binary::Eq, a, b),
        Expr::Gt(a, b) => (Binary::Gt, a, b),
        Expr::Lt(a, b) => (Binary::Lt, a, b),
        _ => unreachable!("expected a binary expression"),
    }
}

#[derive(Clone, Copy, Debug)]
struct Interval {
    lo: f32,
    hi: f32,
    may_nan: bool,
}

impl Interval {
    const NAN: Self = Self {
        lo: f32::INFINITY,
        hi: f32::NEG_INFINITY,
        may_nan: true,
    };
    const UNKNOWN: Self = Self {
        lo: f32::NEG_INFINITY,
        hi: f32::INFINITY,
        may_nan: true,
    };
    const BOOL: Self = Self::range(0.0, 1.0);
    const ZERO: Self = Self::point(0.0);

    const fn range(lo: f32, hi: f32) -> Self {
        Self {
            lo,
            hi,
            may_nan: false,
        }
    }

    const fn point(value: f32) -> Self {
        if value.is_nan() {
            Self::NAN
        } else {
            Self::range(value, value)
        }
    }

    fn union(self, rhs: Self) -> Self {
        Self {
            lo: self.lo.min(rhs.lo),
            hi: self.hi.max(rhs.hi),
            may_nan: self.may_nan || rhs.may_nan,
        }
    }

    fn has_numbers(self) -> bool {
        self.lo <= self.hi
    }

    fn contains_zero(self) -> bool {
        self.lo <= 0.0 && self.hi >= 0.0
    }

    fn is_zero(self) -> bool {
        self.lo == 0.0 && self.hi == 0.0 && !self.may_nan
    }

    fn truth(self) -> Option<bool> {
        if self.is_zero() {
            Some(false)
        } else if !self.contains_zero() {
            Some(true)
        } else {
            None
        }
    }

    fn nonnegative(self) -> bool {
        self.has_numbers() && self.lo >= 0.0 && !self.may_nan
    }

    fn bounded(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite() && !self.may_nan
    }

    fn boolean(value: Option<bool>) -> Self {
        value.map_or(Self::BOOL, |value| Self::point(bool_float(value)))
    }

    fn binary(self, op: Binary, rhs: Self) -> Self {
        match op {
            Binary::Xor => Self::boolean(self.truth().zip(rhs.truth()).map(|(a, b)| a ^ b)),
            Binary::Eq | Binary::Gt | Binary::Lt => {
                if !self.has_numbers() || !rhs.has_numbers() {
                    return Self::ZERO;
                }
                let (always, never) = match op {
                    Binary::Eq => (
                        self.lo == self.hi && self.lo == rhs.lo && rhs.lo == rhs.hi,
                        self.hi < rhs.lo || rhs.hi < self.lo,
                    ),
                    Binary::Gt => (self.lo > rhs.hi, self.hi <= rhs.lo),
                    Binary::Lt => (self.hi < rhs.lo, self.lo >= rhs.hi),
                    _ => unreachable!(),
                };
                if never || (always && !self.may_nan && !rhs.may_nan) {
                    Self::point(bool_float(!never))
                } else {
                    Self::BOOL
                }
            }
            Binary::Max | Binary::Min => {
                let extremum = if matches!(op, Binary::Max) {
                    f32::max
                } else {
                    f32::min
                };
                if !rhs.has_numbers() {
                    return Self::NAN;
                }
                if !self.has_numbers() {
                    return rhs;
                }
                let mut out = Self::range(extremum(self.lo, rhs.lo), extremum(self.hi, rhs.hi));
                if self.may_nan {
                    out = out.union(rhs);
                }
                out.may_nan = rhs.may_nan;
                out
            }
            Binary::Div => {
                if rhs.is_zero() {
                    return Self::point(f32::INFINITY);
                }
                if !rhs.contains_zero() {
                    return self.arithmetic(op, rhs);
                }
                // Evaluate each side of zero independently. At either signed
                // zero BRouter returns infinity, even with a NaN numerator.
                let mut out = Self::point(f32::INFINITY);
                if rhs.lo < 0.0 {
                    let negative = Self::range(rhs.lo, 0.0_f32.next_down());
                    out = out.union(self.arithmetic(op, negative));
                }
                if rhs.hi > 0.0 {
                    let positive = Self::range(0.0_f32.next_up(), rhs.hi);
                    out = out.union(self.arithmetic(op, positive));
                }
                out.may_nan |= rhs.may_nan;
                out
            }
            Binary::Add | Binary::Sub | Binary::Mul => self.arithmetic(op, rhs),
        }
    }

    fn arithmetic(self, op: Binary, rhs: Self) -> Self {
        if !self.has_numbers() || !rhs.has_numbers() {
            return Self::NAN;
        }
        let values = [
            op.eval(self.lo, rhs.lo),
            op.eval(self.lo, rhs.hi),
            op.eval(self.hi, rhs.lo),
            op.eval(self.hi, rhs.hi),
        ];
        if values.iter().any(|v| v.is_nan()) {
            // An indeterminate corner can hide a range of valid interior values.
            if self.lo == self.hi && rhs.lo == rhs.hi {
                return Self::NAN;
            }
            return Self::UNKNOWN;
        }
        let lo = values.into_iter().fold(f32::INFINITY, f32::min);
        let hi = values.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let may_nan = self.may_nan
            || rhs.may_nan
            || (matches!(op, Binary::Mul)
                && ((self.contains_zero() && (rhs.lo.is_infinite() || rhs.hi.is_infinite()))
                    || (rhs.contains_zero() && (self.lo.is_infinite() || self.hi.is_infinite()))));
        Self { lo, hi, may_nan }
    }
}

fn abstract_expr(expr: &Expr, vars: &[Interval], foreign: &[Interval]) -> Interval {
    match expr {
        Expr::Number(value) => Interval::point(*value),
        Expr::Variable(idx) => vars[*idx],
        Expr::ForeignVariable(idx) => foreign.get(*idx).copied().unwrap_or(Interval::UNKNOWN),
        Expr::Lookup { value_indices, .. } => {
            if value_indices.is_empty() {
                Interval::ZERO
            } else {
                Interval::BOOL
            }
        }
        Expr::VariableGet(None) => Interval::NAN,
        Expr::VariableGet(Some(_)) => Interval::UNKNOWN,
        Expr::Switch {
            cond,
            then_br,
            else_br,
        } => match abstract_expr(cond, vars, foreign).truth() {
            Some(true) => abstract_expr(then_br, vars, foreign),
            Some(false) => abstract_expr(else_br, vars, foreign),
            None => {
                abstract_expr(then_br, vars, foreign).union(abstract_expr(else_br, vars, foreign))
            }
        },
        Expr::Or(a, b) | Expr::And(a, b) => {
            let short_circuit = matches!(expr, Expr::Or(..));
            let lhs = abstract_expr(a, vars, foreign).truth();
            if lhs == Some(short_circuit) {
                return Interval::boolean(lhs);
            }
            let rhs = abstract_expr(b, vars, foreign).truth();
            Interval::boolean(if lhs.is_some() || rhs == Some(short_circuit) {
                rhs
            } else {
                None
            })
        }
        Expr::Not(a) => Interval::boolean(abstract_expr(a, vars, foreign).truth().map(|v| !v)),
        Expr::Assign { .. } => unreachable!("abstract evaluation requires top-level assignments"),
        binary => {
            let (op, lhs, rhs) = binary_expr(binary);
            abstract_expr(lhs, vars, foreign).binary(op, abstract_expr(rhs, vars, foreign))
        }
    }
}

fn contains_assignment(expr: &Expr) -> bool {
    match expr {
        Expr::Assign { .. } => true,
        Expr::Switch {
            cond,
            then_br,
            else_br,
        } => {
            contains_assignment(cond)
                || contains_assignment(then_br)
                || contains_assignment(else_br)
        }
        Expr::And(a, b) | Expr::Or(a, b) => contains_assignment(a) || contains_assignment(b),
        Expr::Not(a) => contains_assignment(a),
        Expr::Lookup { .. }
        | Expr::Number(_)
        | Expr::Variable(_)
        | Expr::ForeignVariable(_)
        | Expr::VariableGet(_) => false,
        binary => {
            let (_, lhs, rhs) = binary_expr(binary);
            contains_assignment(lhs) || contains_assignment(rhs)
        }
    }
}

fn analyze(ctx: &CompiledContext, foreign: &[Interval]) -> Option<Vec<Interval>> {
    let mut vars = vec![Interval::ZERO; ctx.total_vars];
    for (slot, &value) in vars.iter_mut().zip(&ctx.initial_global_vars) {
        *slot = Interval::point(value);
    }
    // The parser allows self-reference in the first assignment to a variable.
    // Its value on entry can therefore come from a previous evaluation.
    for expr in &ctx.expressions {
        let Expr::Assign { var_idx, value } = expr else {
            return None;
        };
        if contains_assignment(value) {
            return None;
        }
        vars[*var_idx] = Interval::UNKNOWN;
    }
    for expr in &ctx.expressions {
        if let Expr::Assign { var_idx, value } = expr {
            vars[*var_idx] = abstract_expr(value, &vars, foreign);
        }
    }
    Some(vars)
}

fn named_value(ctx: &CompiledContext, vars: &[Interval], name: &str) -> Interval {
    ctx.var_names
        .get(name)
        .map_or(Interval::ZERO, |&idx| vars[idx])
}

fn effective_grade_cost(base: Interval, grade: Interval) -> Interval {
    if grade.is_zero() {
        base
    } else if grade.contains_zero() {
        grade.union(base)
    } else {
        grade
    }
}

/// Certifies a lower cost per charged section meter from way outputs alone.
/// Profile-wide consumers must also account for node costs and their distance metric.
pub fn certify_min_way_cost_factor(
    ctx: &CompiledContext,
    model_is_kinematic: bool,
    model_is_kinematic_nocost: bool,
) -> f64 {
    // Kinematic energy and recuperation can subtract from the nominal distance cost.
    if model_is_kinematic || model_is_kinematic_nocost {
        return 0.0;
    }
    analyze(ctx, &[]).map_or(0.0, |vars| certify_std_cost(ctx, &vars))
}

pub(super) fn certify_profile_cost_factor(
    way: &CompiledContext,
    node: &CompiledContext,
    model_is_kinematic: bool,
) -> f64 {
    if model_is_kinematic {
        return 0.0;
    }
    let Some(way_vars) = analyze(way, &[]) else {
        return 0.0;
    };
    let min_cf = certify_std_cost(way, &way_vars);
    if min_cf == 0.0 {
        return 0.0;
    }
    let foreign: Vec<_> = way
        .output_var_indices
        .iter()
        .map(|&idx| idx.map_or(Interval::ZERO, |idx| way_vars[idx].union(Interval::ZERO)))
        .collect();
    let node_is_safe = analyze(node, &foreign)
        .is_some_and(|vars| named_value(node, &vars, "initialcost").nonnegative());
    if node_is_safe { min_cf } else { 0.0 }
}

fn certify_std_cost(ctx: &CompiledContext, vars: &[Interval]) -> f64 {
    let get = |name| named_value(ctx, vars, name);
    let backbone = get("istrafficbackbone");
    let turn = get("turncost");
    if backbone.hi > 0.0
        || !turn.nonnegative()
        || f64::from(turn.hi) * 2.0 + 1.0 >= f64::from(i32::MAX)
        || !get("initialcost").nonnegative()
    {
        return 0.0;
    }
    if ctx.global_var("consider_crossing", 0.0) != 0.0 {
        for direction in ["Left", "Right"] {
            for class in 1..=6 {
                let penalty =
                    ctx.global_var(&format!("cost_To{direction}_from_H_class{class}"), 0.0);
                if penalty < 0.0
                    || 2.0 * f64::from(turn.hi) + f64::from(penalty) + 1.0 >= f64::from(i32::MAX)
                {
                    return 0.0;
                }
            }
        }
    }

    let base = get("costfactor");
    let raw_uphill = get("uphillcostfactor");
    let raw_downhill = get("downhillcostfactor");
    let uphill = effective_grade_cost(base, raw_uphill);
    let downhill = effective_grade_cost(base, raw_downhill);
    if ![base, uphill, downhill].into_iter().all(Interval::bounded) {
        return 0.0;
    }
    let magnitude = [base, uphill, downhill]
        .into_iter()
        .fold(0.0_f64, |bound, cf| {
            bound
                .max(f64::from(cf.lo).abs())
                .max(f64::from(cf.hi).abs())
        });
    let epsilon = f64::from(f32::EPSILON);
    if magnitude >= f64::from(f32::MAX) / 8.0 {
        return 0.0;
    }

    // The exact blend is bilinear in the independent weights on [0, 1]^2.
    // Its minimum is at a corner, including the case where both weights are 1.
    // When both grade factors fall back to the same base, use a relative
    // rounding bound so large forbidden factors do not weaken the certificate.
    let lower = if raw_uphill.is_zero() && raw_downhill.is_zero() {
        f64::from(base.lo) * (1.0 - 8.0 * epsilon)
    } else {
        let lo = f64::from(base.lo);
        let up = f64::from(uphill.lo);
        let down = f64::from(downhill.lo);
        lo.min(up).min(down).min(up + down - f64::from(base.hi)) - 16.0 * epsilon * magnitude
    };

    // Bound the conversion of the section distance to f32, multiplication,
    // and the rounded +0.5 before truncation to an integer. Below 0.5 a
    // one-meter section can be free. In [0.5, 1] a deficit of x from unit
    // cost loses at most 2*x*d after rounding an integer distance d.
    let unit_bound = lower.min(1.0) * (1.0 - 2.0 * epsilon) - 2.0 * epsilon;
    (2.0 * unit_bound - 1.0).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use std::{collections::HashMap, sync::Arc};

    use brouter_expressions::{CompiledProfile, LookupMetadata, WayEvaluator};

    use super::*;

    fn context(expressions: Vec<Expr>) -> CompiledContext {
        CompiledContext {
            context: "way".to_owned(),
            expressions,
            var_names: HashMap::from([("costfactor".to_owned(), 0)]),
            total_vars: 4,
            min_write_idx: 0,
            initial_global_vars: vec![],
            output_var_indices: vec![Some(0), Some(1), Some(2), Some(3)],
            lookup_idx_used: vec![],
            no_start_ways: vec![],
            expression_node_count: 0,
        }
    }

    fn number(value: f32) -> Box<Expr> {
        Box::new(Expr::Number(value))
    }

    fn assign(idx: usize, value: Expr) -> Expr {
        Expr::Assign {
            var_idx: idx,
            value: Box::new(value),
        }
    }

    fn lookup(values: &[i32]) -> Box<Expr> {
        Box::new(Expr::Lookup {
            name_idx: 1,
            value_indices: values.to_vec(),
        })
    }

    #[test]
    fn short_circuit_and_inline_lookups_match_ast() {
        let ctx = context(vec![
            assign(
                0,
                Expr::Or(lookup(&[2]), Box::new(assign(1, Expr::ForeignVariable(3)))),
            ),
            assign(
                2,
                Expr::And(
                    lookup(&[2, 3]),
                    Box::new(assign(1, Expr::ForeignVariable(1))),
                ),
            ),
            assign(
                3,
                Expr::Switch {
                    cond: lookup(&[4, 5, 6]),
                    then_br: Box::new(Expr::Variable(1)),
                    else_br: number(-0.0),
                },
            ),
        ]);
        let program = BytecodeProgram::compile(&ctx);
        assert!(program.uses_foreign_vars);
        assert_eq!(program.used_foreign_indices, [1, 3]);
        assert_eq!(program.lookup_values, [4, 5, 6]);
        assert!(
            program
                .instructions
                .iter()
                .any(|i| matches!(i, Instr::LookupOne(1, 2)))
        );
        assert!(
            program
                .instructions
                .iter()
                .any(|i| matches!(i, Instr::LookupTwo(1, 2, 3)))
        );

        let lookups = LookupTable::new("way");
        let mut vars = program.new_vars();
        let mut reference = [0.0; 4];
        let mut outputs = [0.0; 4];
        for value in [2, 3, 5, 0, 4, 0] {
            let ld = [0, value];
            let foreign = [0.0, -4.0, 0.0, 7.0];
            let foreign = if value == 4 {
                None
            } else {
                Some(foreign.as_slice())
            };
            program.evaluate(&mut vars, &ld, &lookups, foreign);
            program.write_outputs(&vars, &mut outputs);
            for expr in &ctx.expressions {
                expr.evaluate(&mut reference, &ld, &lookups, foreign);
            }
            assert_eq!(outputs.map(f32::to_bits), reference.map(f32::to_bits));
        }
    }

    #[test]
    fn floating_point_operators_match_ast() {
        type BinExprCtor = fn(Box<Expr>, Box<Expr>) -> Expr;
        let operations: [BinExprCtor; 11] = [
            Expr::Xor,
            Expr::Add,
            Expr::Sub,
            Expr::Mul,
            Expr::Div,
            Expr::Max,
            Expr::Min,
            Expr::Eq,
            Expr::Gt,
            Expr::Lt,
            Expr::And,
        ];
        let operands = [
            f32::NAN,
            f32::NEG_INFINITY,
            -2.0,
            -0.0,
            0.0,
            2.0,
            f32::INFINITY,
        ];
        let lookups = LookupTable::new("way");
        for operation in operations {
            for lhs in operands {
                for rhs in operands {
                    let ctx = context(vec![assign(0, operation(number(lhs), number(rhs)))]);
                    let program = BytecodeProgram::compile(&ctx);
                    let mut vars = program.new_vars();
                    program.evaluate(&mut vars, &[], &lookups, None);
                    let mut reference = [0.0; 4];
                    ctx.expressions[0].evaluate(&mut reference, &[], &lookups, None);
                    assert!(
                        vars[0].to_bits() == reference[0].to_bits()
                            || (vars[0].is_nan() && reference[0].is_nan())
                    );
                }
            }
        }
    }

    #[test]
    fn first_assignment_can_read_persistent_state() {
        let source = "
---context:global
assign step 2
---context:way
assign count add count step
assign costfactor count
---context:node
assign initialcost 0
";
        let lookups = Arc::new(
            LookupMetadata::from_file(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/fixtures/profiles2/lookups.dat"
            ))
            .unwrap(),
        );
        for skip_opt in [false, true] {
            let profile = Arc::new(
                CompiledProfile::compile(
                    "stateful",
                    source,
                    Arc::clone(&lookups),
                    &HashMap::new(),
                    skip_opt,
                )
                .unwrap(),
            );
            let mut reference = WayEvaluator::new(Arc::clone(&profile));
            let program = BytecodeProgram::compile(&profile.way);
            let mut vars = program.new_vars();
            let mut out = vec![0.0; program.output_len()];
            let ld = lookups.way.new_lookup_data();
            for expected in [2.0_f32, 4.0, 6.0] {
                program.evaluate(&mut vars, &ld, &lookups.way, None);
                program.write_outputs(&vars, &mut out);
                assert_eq!(
                    out[0].to_bits(),
                    reference.evaluate_raw(&ld).cost_factor.to_bits()
                );
                assert_eq!(out[0].to_bits(), expected.to_bits());
            }
            assert_eq!(certify_min_way_cost_factor(&profile.way, false, false), 0.0);
        }
    }

    #[test]
    fn abstract_ranges_handle_branches_nan_and_zero_divisors() {
        let cost = Expr::Switch {
            cond: lookup(&[2]),
            then_br: Box::new(Expr::Max(
                number(1.0),
                Box::new(Expr::Sub(
                    Box::new(Expr::Lookup {
                        name_idx: 1,
                        value_indices: vec![3],
                    }),
                    number(2.0),
                )),
            )),
            else_br: number(2.0),
        };
        let vars = analyze(&context(vec![assign(0, cost)]), &[]).unwrap();
        assert_eq!((vars[0].lo, vars[0].hi, vars[0].may_nan), (1.0, 2.0, false));

        let with_nan = Interval::point(1.0).binary(Binary::Max, Interval::UNKNOWN);
        assert_eq!(with_nan.lo, 1.0);
        assert!(with_nan.may_nan);
        let zero = Interval::UNKNOWN.binary(Binary::Div, Interval::ZERO);
        assert_eq!(
            (zero.lo, zero.hi, zero.may_nan),
            (f32::INFINITY, f32::INFINITY, false)
        );
        let div = Interval::range(1.0, 2.0).binary(Binary::Div, Interval::range(0.0, 2.0));
        assert_eq!((div.lo, div.hi, div.may_nan), (0.5, f32::INFINITY, false));
    }

    #[test]
    fn certification_checks_both_grade_weights_and_non_distance_costs() {
        let certify = |base, up, down, extra| {
            let mut ctx = context(vec![
                assign(0, Expr::Number(base)),
                assign(1, Expr::Number(up)),
                assign(2, Expr::Number(down)),
                assign(3, Expr::Number(extra)),
            ]);
            ctx.var_names.extend([
                ("uphillcostfactor".to_owned(), 1),
                ("downhillcostfactor".to_owned(), 2),
                ("turncost".to_owned(), 3),
            ]);
            certify_min_way_cost_factor(&ctx, false, false)
        };
        assert!((0.99..=1.0).contains(&certify(1.0, 0.0, 0.0, 0.0)));
        assert!((0.99..=1.0).contains(&certify(5.0, 3.0, 3.0, 0.0)));
        assert_eq!(certify(10.0, 3.0, 3.0, 0.0), 0.0);
        assert_eq!(certify(1.0, 0.0, 0.0, -1.0), 0.0);
        assert_eq!(certify(0.49, 0.0, 0.0, 0.0), 0.0);
        assert_eq!(certify(f32::NAN, 0.0, 0.0, 0.0), 0.0);
    }
}
