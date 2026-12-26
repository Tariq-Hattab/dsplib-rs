// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Compares infinite impulse response (IIR) designs, conversions and frequency responses with
//! SciPy.

use std::collections::BTreeMap;
use std::sync::OnceLock;

use num_complex::Complex64;
use serde_json::Value;

use dsplib_filter::bessel::{BesselNorm, bessel, bessel_prototype};
use dsplib_filter::butterworth::{butter, butterworth_prototype};
use dsplib_filter::chebyshev::{cheby1, cheby2, chebyshev_i_prototype, chebyshev_ii_prototype};
use dsplib_filter::elliptic::{ellip, elliptic_prototype};
use dsplib_filter::primitives::design::iir::{
    BandType, Domain, IirCoefficients, IirOutput, bilinear, bilinear_zpk, lp2bp, lp2bp_zpk, lp2bs,
    lp2bs_zpk, lp2hp, lp2hp_zpk, lp2lp, lp2lp_zpk,
};
use dsplib_filter::primitives::design::representation::{
    Pairing, Zpk, sos2tf, sos2zpk, tf2zpk, zpk2sos, zpk2tf,
};
use dsplib_filter::primitives::design::response::{
    FrequencyGrid, freqs, freqs_zpk, freqz, freqz_zpk, group_delay, sosfreqz,
};

fn reference() -> &'static Value {
    static REFERENCE: OnceLock<Value> = OnceLock::new();
    REFERENCE.get_or_init(|| {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/iir_design_and_response_reference_scipy.json"
        );
        let value: Value =
            serde_json::from_slice(&std::fs::read(path).expect("read the SciPy reference"))
                .expect("parse the SciPy reference");
        assert_eq!(value["scipy_version"], "1.17.1");
        value
    })
}

fn reals(value: &Value) -> Vec<f64> {
    serde_json::from_value(value.clone()).expect("a list of numbers")
}

fn complexes(value: &Value) -> Vec<Complex64> {
    let pairs: Vec<[f64; 2]> = serde_json::from_value(value.clone()).expect("a list of pairs");
    pairs
        .iter()
        .map(|[re, im]| Complex64::new(*re, *im))
        .collect()
}

fn zpk(value: &Value) -> Zpk {
    Zpk {
        zeros: complexes(&value["zeros"]),
        poles: complexes(&value["poles"]),
        gain: value["gain"].as_f64().expect("a gain"),
    }
}

fn sections(value: &Value) -> Vec<[f64; 6]> {
    serde_json::from_value(value.clone()).expect("rows of six")
}

fn scale(want: impl Iterator<Item = f64>) -> f64 {
    want.fold(f64::MIN_POSITIVE, f64::max)
}

/// Largest difference relative to the largest reference magnitude.
fn error(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "lengths differ");
    let largest = scale(want.iter().map(|value| value.abs()));
    got.iter()
        .zip(want)
        .map(|(a, b)| if a == b { 0.0 } else { (a - b).abs() })
        .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
        .fold(0.0, f64::max)
        / largest
}

fn error_complex(got: &[Complex64], want: &[Complex64]) -> f64 {
    assert_eq!(got.len(), want.len(), "lengths differ");
    let largest = scale(want.iter().map(|value| value.norm()));
    got.iter()
        .zip(want)
        .map(|(a, b)| if a == b { 0.0 } else { (a - b).norm() })
        .inspect(|error| assert!(error.is_finite(), "nonfinite error {error}"))
        .fold(0.0, f64::max)
        / largest
}

/// The error of [`error_complex`] for two root sets in any order. Each reference
/// root is matched to the nearest unused computed root.
fn error_set(got: &[Complex64], want: &[Complex64]) -> f64 {
    assert_eq!(got.len(), want.len(), "root counts differ");
    let largest = scale(want.iter().map(|value| value.norm()));
    let mut unused: Vec<Complex64> = got.to_vec();
    let mut worst = 0.0_f64;
    for root in want {
        let (index, distance) = unused
            .iter()
            .enumerate()
            .map(|(index, other)| (index, (other - root).norm()))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .expect("a root is left");
        unused.remove(index);
        assert!(distance.is_finite(), "nonfinite root distance {distance}");
        worst = worst.max(distance);
    }
    worst / largest
}

fn error_zpk(got: &Zpk, want: &Zpk) -> f64 {
    error_complex(&got.zeros, &want.zeros)
        .max(error_complex(&got.poles, &want.poles))
        .max(error(&[got.gain], &[want.gain]))
}

fn error_sections(got: &[[f64; 6]], want: &[[f64; 6]]) -> f64 {
    assert_eq!(got.len(), want.len(), "section counts differ");
    error(got.as_flattened(), want.as_flattened())
}

/// The largest error per category, checked against each category's bound
/// after every value is printed.
#[derive(Default)]
struct Errors(BTreeMap<&'static str, (f64, String)>);

impl Errors {
    fn record(&mut self, category: &'static str, case: impl Into<String>, value: f64) {
        let entry = self.0.entry(category).or_insert((0.0, String::new()));
        if value > entry.0 || entry.1.is_empty() {
            *entry = (value, case.into());
        }
    }

    fn check(&self, bounds: &[(&str, f64)]) {
        for (category, (value, case)) in &self.0 {
            eprintln!("{category}: {value:e} ({case})");
        }
        for (category, (value, case)) in &self.0 {
            let bound = bounds
                .iter()
                .find(|(name, _)| name == category)
                .unwrap_or_else(|| panic!("no bound for {category}"))
                .1;
            assert!(
                *value <= bound,
                "{category}: {value:e} above {bound:e} ({case})"
            );
        }
    }
}

fn norm(name: &str) -> BesselNorm {
    match name {
        "phase" => BesselNorm::Phase,
        "delay" => BesselNorm::Delay,
        "mag" => BesselNorm::Magnitude,
        other => panic!("unknown norm {other}"),
    }
}

#[test]
fn analog_prototypes_match_reference() {
    let mut errors = Errors::default();
    for case in reference()["prototypes"].as_array().unwrap() {
        let order = case["order"].as_u64().unwrap() as usize;
        let want = zpk(&case["zpk"]);
        let kind = case["kind"].as_str().unwrap();
        let (category, got) = match kind {
            "butter" => ("butterworth_prototype", butterworth_prototype(order)),
            "cheby1" => (
                "chebyshev_i_prototype",
                chebyshev_i_prototype(order, case["rp"].as_f64().unwrap()),
            ),
            "cheby2" => (
                "chebyshev_ii_prototype",
                chebyshev_ii_prototype(order, case["rs"].as_f64().unwrap()),
            ),
            "ellip" => (
                "elliptic_prototype",
                elliptic_prototype(
                    order,
                    case["rp"].as_f64().unwrap(),
                    case["rs"].as_f64().unwrap(),
                ),
            ),
            "bessel" => (
                "bessel_prototype",
                bessel_prototype(order, norm(case["norm"].as_str().unwrap())),
            ),
            other => panic!("unknown prototype {other}"),
        };
        let got = got.unwrap();
        errors.record(category, format!("{case}"), error_zpk(&got, &want));
    }
    errors.check(&[
        ("butterworth_prototype", 1e-15),
        ("chebyshev_i_prototype", 1e-14),
        ("chebyshev_ii_prototype", 1e-14),
        ("elliptic_prototype", 1e-14),
        ("bessel_prototype", 1e-12),
    ]);
}

#[test]
fn transforms_match_reference() {
    let mut errors = Errors::default();
    let pair = |value: &Value| (reals(&value[0]), reals(&value[1]));
    for case in reference()["transforms"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let source = zpk(&case["zpk"]);
        let zpk_cases = [
            ("lp2lp_zpk", lp2lp_zpk(&source, 2.5)),
            ("lp2hp_zpk", lp2hp_zpk(&source, 0.7)),
            ("lp2bp_zpk", lp2bp_zpk(&source, 1.3, 0.4)),
            ("lp2bs_zpk", lp2bs_zpk(&source, 1.3, 0.4)),
            ("bilinear_zpk", bilinear_zpk(&source, 10.0)),
        ];
        for (category, got) in zpk_cases {
            errors.record(
                category,
                name,
                error_zpk(&got.unwrap(), &zpk(&case[category])),
            );
        }
        let (b, a) = (reals(&case["b"]), reals(&case["a"]));
        let ba_cases = [
            ("lp2lp", lp2lp(&b, &a, 2.5)),
            ("lp2hp", lp2hp(&b, &a, 0.7)),
            ("lp2bp", lp2bp(&b, &a, 1.3, 0.4)),
            ("lp2bs", lp2bs(&b, &a, 1.3, 0.4)),
            ("bilinear", bilinear(&b, &a, 10.0)),
        ];
        for (category, got) in ba_cases {
            let (got_b, got_a) = got.unwrap();
            let (want_b, want_a) = pair(&case[category]);
            errors.record(
                category,
                name,
                error(&got_b, &want_b).max(error(&got_a, &want_a)),
            );
        }
    }
    // The reference comes from Windows. On Linux `lp2bp_zpk` differs by 1.6e-16.
    errors.check(&[
        ("lp2lp_zpk", 0.0),
        ("lp2hp_zpk", 0.0),
        ("lp2bp_zpk", 1e-15),
        ("lp2bs_zpk", 0.0),
        ("bilinear_zpk", 0.0),
        ("lp2lp", 0.0),
        ("lp2hp", 0.0),
        ("lp2bp", 0.0),
        ("lp2bs", 0.0),
        ("bilinear", 0.0),
    ]);
}

/// Runs one reference design through the matching shortcut.
fn design(case: &Value, output: IirOutput) -> IirCoefficients {
    let args = case["args"].as_array().unwrap();
    let kwargs = &case["kwargs"];
    let number = |index: usize| args[index].as_f64().unwrap();
    let edges = |value: &Value| -> Vec<f64> {
        value
            .as_f64()
            .map_or_else(|| reals(value), |single| vec![single])
    };
    let band = match kwargs["btype"].as_str().unwrap() {
        "low" => BandType::Lowpass,
        "high" => BandType::Highpass,
        "bandpass" => BandType::Bandpass,
        "bandstop" => BandType::Bandstop,
        other => panic!("unknown band {other}"),
    };
    let domain = if kwargs["analog"].as_bool() == Some(true) {
        Domain::Analog
    } else if let Some(sample_rate_hz) = kwargs["fs"].as_f64() {
        Domain::Sampled { sample_rate_hz }
    } else {
        Domain::Digital
    };
    let order = args[0].as_u64().unwrap() as usize;
    match case["family"].as_str().unwrap() {
        "butter" => butter(order, &edges(&args[1]), band, domain, output),
        "cheby1" => cheby1(order, number(1), &edges(&args[2]), band, domain, output),
        "cheby2" => cheby2(order, number(1), &edges(&args[2]), band, domain, output),
        "ellip" => ellip(
            order,
            number(1),
            number(2),
            &edges(&args[3]),
            band,
            domain,
            output,
        ),
        "bessel" => bessel(
            order,
            &edges(&args[1]),
            band,
            domain,
            output,
            norm(kwargs["norm"].as_str().unwrap_or("phase")),
        ),
        other => panic!("unknown family {other}"),
    }
    .unwrap()
}

#[test]
fn iirfilter_matches_reference_in_every_output_form() {
    let mut errors = Errors::default();
    for case in reference()["designs"].as_array().unwrap() {
        let name = format!("{} {} {}", case["family"], case["args"], case["kwargs"]);
        let family = case["family"].as_str().unwrap();
        let category = |form: &str| -> &'static str {
            match (family == "bessel", form) {
                (false, "zpk") => "zpk",
                (false, "ba") => "ba",
                (false, _) => "sos",
                (true, "zpk") => "bessel zpk",
                (true, "ba") => "bessel ba",
                (true, _) => "bessel sos",
            }
        };
        let IirCoefficients::Zpk(got) = design(case, IirOutput::Zpk) else {
            panic!("{name}: not zeros, poles and gain");
        };
        errors.record(category("zpk"), &name, error_zpk(&got, &zpk(&case["zpk"])));
        let IirCoefficients::Ba {
            numerator,
            denominator,
        } = design(case, IirOutput::Ba)
        else {
            panic!("{name}: not a transfer function");
        };
        errors.record(
            category("ba"),
            &name,
            error(&numerator, &reals(&case["b"])).max(error(&denominator, &reals(&case["a"]))),
        );
        let IirCoefficients::Sos(got) = design(case, IirOutput::Sos) else {
            panic!("{name}: not sections");
        };
        errors.record(
            category("sos"),
            &name,
            error_sections(&got, &sections(&case["sos"])),
        );
    }
    errors.check(&[
        ("zpk", 1e-14),
        ("ba", 1e-14),
        ("sos", 1e-14),
        ("bessel zpk", 1e-13),
        ("bessel ba", 1e-13),
        ("bessel sos", 1e-13),
    ]);
}

#[test]
fn zpk2sos_matches_reference_for_every_pairing() {
    let mut errors = Errors::default();
    let mut checked = 0;
    for case in reference()["pairings"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let source = zpk(&case["zpk"]);
        let analog = case["analog"].as_bool().unwrap();
        for (key, pairing) in [
            ("nearest", Pairing::Nearest),
            ("keep_odd", Pairing::KeepOdd),
            ("minimal", Pairing::Minimal),
        ] {
            let Some(want) = case.get(key) else {
                continue;
            };
            let got = zpk2sos(&source, pairing, analog).unwrap();
            let category = if analog { "analog minimal" } else { key };
            errors.record(category, name, error_sections(&got, &sections(want)));
            checked += 1;
        }
        if analog {
            assert!(zpk2sos(&source, Pairing::Nearest, true).is_err());
        }
    }
    assert!(checked > 60, "{checked} conversions");
    errors.check(&[
        ("nearest", 0.0),
        ("keep_odd", 0.0),
        ("minimal", 0.0),
        ("analog minimal", 0.0),
    ]);
}

#[test]
fn form_conversions_match_reference() {
    let mut errors = Errors::default();
    for (index, case) in reference()["conversions"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let name = format!("conversion {index}");
        if case["kind"] == "tf2zpk" {
            let got = tf2zpk(&reals(&case["b"]), &reals(&case["a"])).unwrap();
            let want = zpk(&case["zpk"]);
            // A root of multiplicity m moves by about eps^(1/m) under rounding,
            // so NumPy's roots and these agree only that far.
            let repeated = [&want.zeros, &want.poles].iter().any(|roots| {
                roots
                    .iter()
                    .enumerate()
                    .any(|(i, a)| roots[..i].iter().any(|b| (a - b).norm() < 1e-2))
            });
            errors.record(
                if repeated {
                    "tf2zpk repeated roots"
                } else {
                    "tf2zpk"
                },
                &name,
                error_set(&got.zeros, &want.zeros)
                    .max(error_set(&got.poles, &want.poles))
                    .max(error(&[got.gain], &[want.gain])),
            );
            continue;
        }
        let source = zpk(&case["zpk"]);
        let (b, a) = zpk2tf(&source).unwrap();
        errors.record(
            "zpk2tf",
            &name,
            error(&b, &reals(&case["zpk2tf"][0])).max(error(&a, &reals(&case["zpk2tf"][1]))),
        );
        let rows = sections(&case["sos"]);
        let (b, a) = sos2tf(&rows);
        errors.record(
            "sos2tf",
            &name,
            error(&b, &reals(&case["sos2tf"][0])).max(error(&a, &reals(&case["sos2tf"][1]))),
        );
        // Each section's two roots may come out of the root solve in either order.
        let got = sos2zpk(&rows).unwrap();
        let want = zpk(&case["sos2zpk"]);
        let mut worst = error(&[got.gain], &[want.gain]);
        for (got_roots, want_roots) in [(&got.zeros, &want.zeros), (&got.poles, &want.poles)] {
            for (got_pair, want_pair) in got_roots.chunks(2).zip(want_roots.chunks(2)) {
                worst = worst.max(error_set(got_pair, want_pair));
            }
        }
        errors.record("sos2zpk", &name, worst);
    }
    errors.check(&[
        ("tf2zpk", 1e-13),
        ("tf2zpk repeated roots", 1e-3),
        ("zpk2tf", 1e-14),
        ("sos2tf", 0.0),
        ("sos2zpk", 1e-14),
    ]);
}

#[test]
fn real_transfer_functions_require_conjugates_in_each_polynomial() {
    let a = Complex64::new(1.0, 2.0);
    let b = Complex64::new(3.0, 2.0);
    let mut source = Zpk {
        zeros: vec![a, b.conj(), b, a.conj()],
        poles: vec![Complex64::new(-0.0, 1.0), Complex64::new(0.0, -1.0)],
        gain: 1.0,
    };
    let (numerator, denominator) = zpk2tf(&source).unwrap();
    // SciPy 1.17.1, with the same unsorted roots.
    assert_eq!(numerator, [1.0, -8.0, 30.0, -56.0, 65.0]);
    assert_eq!(denominator, [1.0, 0.0, 1.0]);
    source.zeros.truncate(2);
    assert!(zpk2tf(&source).is_err());
    std::mem::swap(&mut source.zeros, &mut source.poles);
    assert!(zpk2tf(&source).is_err());
    source.poles = vec![a, a, a.conj()];
    assert!(zpk2tf(&source).is_err());
}

#[test]
fn zero_numerator_has_zero_gain_and_no_finite_zeros() {
    let result = tf2zpk(&[0.0, 0.0], &[1.0, -0.5]).unwrap();
    assert!(result.zeros.is_empty());
    assert_eq!(result.gain, 0.0);
    assert_eq!(result.poles, [Complex64::new(0.5, 0.0)]);
}

#[test]
fn frequency_responses_match_reference() {
    let reference = &reference()["responses"];
    let (b, a) = (reals(&reference["b"]), reals(&reference["a"]));
    let rows = sections(&reference["sos"]);
    let digital = zpk(&reference["zpk"]);
    let (analog_b, analog_a) = (reals(&reference["analog_b"]), reals(&reference["analog_a"]));
    let analog = zpk(&reference["analog_zpk"]);
    let hz = reals(&reference["hz"]);
    let fs = reference["fs"].as_f64().unwrap();
    let rad = reals(&reference["rad"]);
    let tau = std::f64::consts::TAU;
    let at_hz = FrequencyGrid::Frequencies(&hz);
    let at_rad = FrequencyGrid::Frequencies(&rad);
    let count = FrequencyGrid::Count;
    let mut errors = Errors::default();
    for case in reference["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let got = match name {
            "freqz count" => freqz(&b, &a, count(64), false, false, tau),
            "freqz whole" => freqz(&b, &a, count(64), true, false, tau),
            "freqz nyquist" => freqz(&b, &a, count(65), false, true, tau),
            "freqz hz" => freqz(&b, &a, at_hz, false, false, fs),
            "freqz fir" => freqz(&[0.25, 0.5, 0.25], &[1.0], count(16), false, false, tau),
            "sosfreqz count" => sosfreqz(&rows, count(64), false, tau),
            "sosfreqz whole hz" => sosfreqz(&rows, count(33), true, fs),
            "sosfreqz hz" => sosfreqz(&rows, at_hz, false, fs),
            "freqz_zpk count" => freqz_zpk(&digital, count(64), false, tau),
            "freqz_zpk whole" => freqz_zpk(&digital, count(64), true, tau),
            "freqz_zpk hz" => freqz_zpk(&digital, at_hz, false, fs),
            "freqs count" => freqs(&analog_b, &analog_a, count(50)),
            "freqs rad" => freqs(&analog_b, &analog_a, at_rad),
            "freqs_zpk count" => Ok(freqs_zpk(&analog, count(50))),
            "freqs_zpk rad" => Ok(freqs_zpk(&analog, at_rad)),
            other => panic!("unknown response {other}"),
        }
        .unwrap();
        let category = name.split(' ').next().unwrap();
        errors.record(
            "frequencies",
            name,
            error(&got.frequencies, &reals(&case["w"])),
        );
        let category = match category {
            "freqz" if name == "freqz fir" => "freqz fir",
            "freqz" => "freqz",
            "sosfreqz" => "sosfreqz",
            "freqz_zpk" => "freqz_zpk",
            "freqs" => "freqs",
            _ => "freqs_zpk",
        };
        errors.record(
            category,
            name,
            error_complex(&got.response, &complexes(&case["h"])),
        );
    }
    for case in reference["group_delay"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let grid = reals(&case["w"]);
        let got = match name {
            "group_delay count" => group_delay(&b, &a, count(64), false, tau),
            "group_delay whole" => group_delay(&b, &a, count(64), true, tau),
            "group_delay hz" => group_delay(
                &b,
                &a,
                FrequencyGrid::Frequencies(&hz[..hz.len() - 1]),
                false,
                fs,
            ),
            other => panic!("unknown delay {other}"),
        }
        .unwrap();
        errors.record("frequencies", name, error(&got.frequencies, &grid));
        errors.record(
            "group_delay",
            name,
            error(&got.delay, &reals(&case["delay"])),
        );
    }
    // The reference comes from Windows. The Linux exponential rounds differently.
    // One unit in its last place moves this `freqz` response by up to 4.9e-14.
    errors.check(&[
        ("frequencies", 0.0),
        ("freqz", 1e-13),
        ("freqz fir", 1e-15),
        ("sosfreqz", 1e-14),
        ("freqz_zpk", 1e-14),
        ("freqs", 1e-15),
        ("freqs_zpk", 1e-15),
        ("group_delay", 1e-14),
    ]);
}
