//! Exact point counts for nonsingular short Weierstrass curves over odd prime fields.
//! Build with `rustc --edition=2021 -O point_count.rs -o point-count`.
//! Usage: point-count P A B [EXPECTED_TRACE]
use std::fmt::Write;

pub const MAX_PRIME: u32 = 1_000_003;

#[derive(Debug, PartialEq, Eq)]
pub struct PointCount {
    pub prime: u32,
    pub a: u32,
    pub b: u32,
    pub affine: u32,
    pub total: u32,
    pub trace: i64,
}

fn is_prime(n: u32) -> bool {
    if n < 3 || n % 2 == 0 {
        return false;
    }
    let mut divisor = 3;
    while divisor <= n / divisor {
        if n % divisor == 0 {
            return false;
        }
        divisor += 2;
    }
    true
}

/// Count one point at infinity and all affine solutions to y² = x³ + ax + b.
pub fn point_count(prime: u32, a: i64, b: i64) -> Result<PointCount, String> {
    if prime > MAX_PRIME || !is_prime(prime) {
        return Err(format!("P must be an odd prime in 3..={}", MAX_PRIME));
    }
    let p = u64::from(prime);
    let a = a.rem_euclid(i64::from(prime)) as u64;
    let b = b.rem_euclid(i64::from(prime)) as u64;
    if (4 * (a * a % p) * a + 27 * b * b) % p == 0 {
        return Err("singular curve at this prime (zero discriminant)".to_string());
    }

    // Each nonzero square occurs for exactly one pair {y, -y}.
    let mut roots = vec![0_u8; prime as usize];
    roots[0] = 1;
    for y in 1..=(p - 1) / 2 {
        roots[(y * y % p) as usize] = 2;
    }
    let mut affine = 0;
    for x in 0..p {
        let rhs = (((x * x % p) + a) * x + b) % p;
        affine += u32::from(roots[rhs as usize]);
    }
    let total = affine + 1;
    Ok(PointCount {
        prime, a: a as u32, b: b as u32, affine, total,
        trace: i64::from(prime) + 1 - i64::from(total),
    })
}

impl PointCount {
    pub fn receipt(&self, expected: Option<i64>) -> String {
        let mut json = format!(
            "{{\"schema\":\"ec-point-count/v1\",\"method\":\"quadratic_residue_table\",\"prime\":{},\"a\":{},\"b\":{},\"affine_points\":{},\"points_at_infinity\":1,\"total_points\":{},\"trace\":{}",
            self.prime, self.a, self.b, self.affine, self.total, self.trace
        );
        if let Some(value) = expected {
            write!(json, ",\"expected_trace\":{},\"matches\":{}", value, self.trace == value).unwrap();
        }
        json.push('}');
        json
    }
}

/// For embedding in another CLI, pass the subcommand's arguments only.
/// Returns exit code 0 for success, 1 for a mismatch, and an error for invalid input.
pub fn run(args: &[String]) -> Result<i32, String> {
    if args.len() < 3 || args.len() > 4 {
        return Err("usage: point-count P A B [EXPECTED_TRACE]".to_string());
    }
    let p = args[0].parse().map_err(|_| "P must be an unsigned integer")?;
    let a = args[1].parse().map_err(|_| "A must be a signed 64 bit integer")?;
    let b = args[2].parse().map_err(|_| "B must be a signed 64 bit integer")?;
    let expected = args.get(3).map(|s| s.parse::<i64>()).transpose()
        .map_err(|_| "EXPECTED_TRACE must be a signed 64 bit integer")?;
    let result = point_count(p, a, b)?;
    println!("{}", result.receipt(expected));
    Ok(i32::from(expected.is_some() && expected != Some(result.trace)))
}

#[allow(dead_code)]
fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let status = run(&args).unwrap_or_else(|message| {
        eprintln!("{}", message);
        2
    });
    std::process::exit(status);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agrees_with_all_pairs_on_small_fields() {
        for p in [3_i64, 5, 7, 11, 13, 17, 19, 23] {
            for a in 0..p {
                for b in 0..p {
                    // A singular point satisfies f(x) = f'(x) = 0.
                    let singular = (0..p).any(|x| {
                        (x.pow(3) + a*x + b) % p == 0 && (3*x*x + a) % p == 0
                    });
                    let result = point_count(p as u32, a, b);
                    if singular {
                        assert!(result.is_err());
                        continue;
                    }
                    let mut count = 0;
                    for x in 0..p {
                        for y in 0..p {
                            if (y*y - x.pow(3) - a*x - b) % p == 0 {
                                count += 1;
                            }
                        }
                    }
                    let got = result.unwrap();
                    assert_eq!(got.affine, count);
                    assert_eq!(got.total, count + 1);
                    assert_eq!(got.trace, p - i64::from(count));
                    assert!(got.trace.pow(2) <= 4*p);
                }
            }
        }
    }

    #[test]
    fn accepts_known_example_and_detects_wrong_answer() {
        assert_eq!(point_count(5, 1, 1).unwrap().trace, -3);
        for (reference, code) in [("-3", 0), ("-2", 1)] {
            let args = ["5", "1", "1", reference].map(String::from);
            assert_eq!(run(&args), Ok(code));
        }
    }

    #[test]
    fn agrees_with_reference_newform() {
        let mut count = 0;
        for row in include_str!("../examples/point-lab/reference.csv").lines().skip(1) {
            let (prime, coefficient) = row.split_once(',').expect("reference CSV row");
            let prime: u32 = prime.parse().unwrap();
            let coefficient: i64 = coefficient.parse().unwrap();
            assert_eq!(point_count(prime, 1, 1).unwrap().trace, coefficient, "p={prime}");
            count += 1;
        }
        assert_eq!(count, 166);
    }

    #[test]
    fn rejects_unsupported_fields_and_singular_curves() {
        for p in [0, 1, 2, 9, 25, 121, 1_000_005, u32::MAX] {
            assert!(point_count(p, 1, 1).is_err());
        }
        assert!(point_count(31, 1, 1).is_err());
    }

    #[test]
    fn handles_full_input_range() {
        let p = MAX_PRIME;
        let got = point_count(p, i64::MIN, i64::MAX).unwrap();
        let expected = point_count(p, i64::MIN.rem_euclid(p.into()), i64::MAX.rem_euclid(p.into())).unwrap();
        assert_eq!(got, expected);
        assert!(got.trace.pow(2) <= 4*i64::from(p));
    }
}
