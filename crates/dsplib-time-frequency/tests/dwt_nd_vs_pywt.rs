// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The two-dimensional and n-dimensional wavelet transforms against PyWavelets. References:
//! `tests/data/dwt_nd_reference_pywt.json`, written by
//! `crates/dsplib-time-frequency/scripts/make_reference_dwt_nd.py`.

use std::collections::BTreeMap;
use std::ops::Range;

use serde_json::Value;

use dsplib_time_frequency::DwtWavelet;
use dsplib_time_frequency::dwt::{
    Detail2, DwtMode, MraTransformNd, MultilevelBands, NdArray, NdBands, PacketOrder,
    SeparableCoefficients, Swt2Level, SwtOptions, Wavedec2, WaveletCoefficients,
    WaveletPacketNodeNd, array_to_coeffs, coeffs_to_array, dwt2, dwtn, dwtn_max_level, fswavedecn,
    fswaverecn, idwt2, idwtn, imra2, imran, iswt2, iswtn, mra2, mran, ravel_coeffs, swt2, swtn,
    unravel_coeffs, wavedec, wavedec2, wavedecn, wavedecn_shapes, wavedecn_size,
    wavelet_packet_level_2d, wavelet_packet_level_nd, wavelet_packet_paths_2d,
    wavelet_packet_paths_nd, wavelet_packet_reconstruct_2d, wavelet_packet_reconstruct_nd,
    waverec2, waverecn,
};

fn parse<T: serde::de::DeserializeOwned>(value: &Value) -> T {
    serde_json::from_value(value.clone()).unwrap()
}

fn reference() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/dwt_nd_reference_pywt.json"
    );
    let reference: Value =
        serde_json::from_slice(&std::fs::read(path).expect("read the PyWavelets reference"))
            .unwrap();
    assert_eq!(reference["pywt_version"], "1.8.0");
    reference
}

fn input(reference: &Value, case: &Value) -> NdArray {
    parse(&reference["inputs"][case["input"].as_str().unwrap()])
}

/// The arguments most cases share.
struct Arguments {
    wavelets: Vec<DwtWavelet>,
    modes: Vec<DwtMode>,
    axes: Option<Vec<usize>>,
    what: String,
}

fn arguments(case: &Value) -> Arguments {
    let wavelets: Vec<DwtWavelet> = parse(&case["wavelets"]);
    let modes: Vec<DwtMode> = case.get("modes").map(parse).unwrap_or_default();
    let axes: Option<Vec<usize>> = parse(&case["axes"]);
    let what = format!("{wavelets:?} {modes:?} axes {axes:?}");
    Arguments {
        wavelets,
        modes,
        axes,
        what,
    }
}

fn pair(axes: Option<&Vec<usize>>) -> Option<[usize; 2]> {
    axes.map(|axes| [axes[0], axes[1]])
}

/// The largest difference seen, and how many compared arrays were bit-equal.
#[derive(Default)]
struct Tally {
    worst: f64,
    exact: usize,
    arrays: usize,
}

impl Tally {
    fn array(&mut self, ours: &NdArray, theirs: &NdArray, what: &str) {
        assert_eq!(ours.shape(), theirs.shape(), "{what}");
        let worst = ours
            .values()
            .iter()
            .zip(theirs.values())
            .inspect(|(a, b)| assert!(a.is_finite() && b.is_finite(), "{a} vs {b}"))
            .fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        self.worst = self.worst.max(worst);
        self.arrays += 1;
        self.exact += usize::from(ours.values() == theirs.values());
    }

    fn bands(&mut self, ours: &NdBands, theirs: &NdBands, what: &str) {
        assert!(ours.keys().eq(theirs.keys()), "{what}");
        for (key, band) in ours {
            self.array(band, &theirs[key], &format!("{what} band {key}"));
        }
    }

    fn multilevel(
        &mut self,
        ours: &MultilevelBands<NdArray>,
        theirs: &MultilevelBands<NdArray>,
        what: &str,
    ) {
        self.array(&ours.approximation, &theirs.approximation, what);
        assert_eq!(ours.details.len(), theirs.details.len(), "{what}");
        for (a, b) in ours.details.iter().zip(&theirs.details) {
            self.bands(a, b, what);
        }
    }

    fn detail2(&mut self, ours: &Detail2, theirs: &Detail2, what: &str) {
        self.array(&ours.horizontal, &theirs.horizontal, what);
        self.array(&ours.vertical, &theirs.vertical, what);
        self.array(&ours.diagonal, &theirs.diagonal, what);
    }

    /// Trims `ours` to the original shape before comparing the two arrays.
    fn leading(&mut self, ours: &NdArray, original: &NdArray, what: &str) {
        let ranges: Vec<Range<usize>> = original.shape().iter().map(|size| 0..*size).collect();
        self.array(&ours.slice(&ranges).expect(what), original, what);
    }

    fn report(&self, name: &str) {
        println!(
            "{name} worst={:.3e} bit-equal {} of {} arrays",
            self.worst, self.exact, self.arrays
        );
    }
}

const HAAR: [DwtWavelet; 1] = [DwtWavelet::Daubechies(1)];
const SYMMETRIC: [DwtMode; 1] = [DwtMode::Symmetric];

#[test]
fn dwtn_and_idwtn_match_reference() {
    let reference = reference();
    let (mut forward, mut inverse) = (Tally::default(), Tally::default());
    for case in reference["dwtn"].as_array().unwrap() {
        let x = input(&reference, case);
        let a = arguments(case);
        let ours = dwtn(&x, &a.wavelets, &a.modes, a.axes.as_deref()).expect(&a.what);
        let theirs: NdBands = parse(&case["bands"]);
        forward.bands(&ours, &theirs, &a.what);
        let back = idwtn(&theirs, &a.wavelets, &a.modes, a.axes.as_deref()).expect(&a.what);
        let shape: Vec<usize> = parse(&case["inverse_shape"]);
        assert_eq!(back.shape(), shape, "{}", a.what);
        inverse.leading(&back, &x, &a.what);
    }
    for case in reference["idwtn"].as_array().unwrap() {
        let a = arguments(case);
        let bands: NdBands = parse(&case["bands"]);
        let ours = idwtn(&bands, &a.wavelets, &a.modes, a.axes.as_deref()).expect(&a.what);
        inverse.array(&ours, &parse(&case["output"]), &a.what);
    }
    forward.report("dwtn");
    inverse.report("idwtn");
    assert!(forward.worst < 1e-13, "{}", forward.worst);
    assert!(inverse.worst < 5e-12, "{}", inverse.worst);

    let x: NdArray = parse(&reference["inputs"]["odd2"]);
    let bands = dwtn(&x, &HAAR, &SYMMETRIC, None).unwrap();
    assert!(dwtn(&x, &HAAR, &SYMMETRIC, Some(&[2])).is_err());
    assert!(dwtn(&x, &[HAAR[0]; 3], &SYMMETRIC, None).is_err());
    assert!(dwtn(&x, &HAAR, &[DwtMode::Zero; 3], None).is_err());
    let column = NdArray::new(vec![1, 4], vec![1.0; 4]).unwrap();
    assert!(dwtn(&column, &HAAR, &[DwtMode::Reflect], None).is_err());
    assert!(idwtn(&NdBands::new(), &HAAR, &SYMMETRIC, None).is_err());
    let mut uneven = bands.clone();
    uneven.insert("ad".to_owned(), x.clone());
    assert!(idwtn(&uneven, &HAAR, &SYMMETRIC, None).is_err());
    let mut misnamed = bands.clone();
    misnamed.insert("ah".to_owned(), bands["aa"].clone());
    assert!(idwtn(&misnamed, &HAAR, &SYMMETRIC, None).is_err());
    assert!(idwtn(&bands, &HAAR, &SYMMETRIC, Some(&[0])).is_err());
    assert!(NdArray::new(vec![2, 3], vec![0.0; 5]).is_err());
    assert!(NdArray::new(vec![2, 0], Vec::new()).is_err());
}

#[test]
fn dwt2_and_idwt2_match_reference() {
    let reference = reference();
    let (mut forward, mut inverse) = (Tally::default(), Tally::default());
    for case in reference["dwt2"].as_array().unwrap() {
        let x = input(&reference, case);
        let a = arguments(case);
        let axes = pair(a.axes.as_ref());
        let (approximation, details) = dwt2(&x, &a.wavelets, &a.modes, axes).expect(&a.what);
        let theirs: Detail2 = parse(&case["details"]);
        forward.array(&approximation, &parse(&case["approximation"]), &a.what);
        forward.detail2(&details, &theirs, &a.what);
        let keep: Vec<bool> = parse(&case["keep"]);
        let all = [
            &approximation,
            &theirs.horizontal,
            &theirs.vertical,
            &theirs.diagonal,
        ];
        let kept: [Option<&NdArray>; 4] = std::array::from_fn(|i| keep[i].then_some(all[i]));
        let back = idwt2(kept, &a.wavelets, &a.modes, axes).expect(&a.what);
        inverse.array(&back, &parse(&case["inverse"]), &a.what);
    }
    forward.report("dwt2");
    inverse.report("idwt2");
    assert!(forward.worst < 1e-14, "{}", forward.worst);
    assert!(inverse.worst < 1e-14, "{}", inverse.worst);
    let line = NdArray::new(vec![6], vec![1.0; 6]).unwrap();
    assert!(dwt2(&line, &HAAR, &SYMMETRIC, None).is_err());
    assert!(idwt2([None; 4], &HAAR, &SYMMETRIC, None).is_err());
}

#[test]
fn wavedecn_and_waverecn_match_reference() {
    let reference = reference();
    let (mut forward, mut inverse) = (Tally::default(), Tally::default());
    for case in reference["wavedecn"].as_array().unwrap() {
        let x = input(&reference, case);
        let a = arguments(case);
        let level: Option<usize> = parse(&case["level"]);
        let axes = a.axes.as_deref();
        let ours = wavedecn(&x, &a.wavelets, &a.modes, level, axes).expect(&a.what);
        let theirs: MultilevelBands<NdArray> = parse(&case["coeffs"]);
        forward.multilevel(&ours, &theirs, &a.what);
        let back = waverecn(&theirs, &a.wavelets, &a.modes, axes).expect(&a.what);
        inverse.array(&back, &parse(&case["reconstructed"]), &a.what);
        inverse.leading(&back, &x, &a.what);
        let deepest = dwtn_max_level(x.shape(), &a.wavelets, axes).unwrap();
        assert_eq!(
            deepest as u64,
            case["max_level"].as_u64().unwrap(),
            "{}",
            a.what
        );
        let shapes = wavedecn_shapes(x.shape(), &a.wavelets, &a.modes, level, axes).unwrap();
        let expected: MultilevelBands<Vec<usize>> = parse(&case["shapes"]);
        assert_eq!(shapes, expected, "{}", a.what);
        assert_eq!(
            wavedecn_size(&shapes) as u64,
            case["size"].as_u64().unwrap()
        );
        if level.is_some() {
            assert_eq!(shapes, ours.shapes(), "{}", a.what);
        }
    }
    for case in reference["missing_bands"].as_array().unwrap() {
        let wavelets: Vec<DwtWavelet> = parse(&case["wavelets"]);
        let modes: Vec<DwtMode> = parse(&case["modes"]);
        let coeffs: MultilevelBands<NdArray> = parse(&case["coeffs"]);
        let ours = waverecn(&coeffs, &wavelets, &modes, None).unwrap();
        inverse.array(&ours, &parse(&case["output"]), "missing bands");
    }
    for case in reference["loose_shapes"].as_array().unwrap() {
        let a = arguments(case);
        let shape: Vec<usize> = parse(&case["shape"]);
        let shapes = wavedecn_shapes(&shape, &a.wavelets, &a.modes, None, a.axes.as_deref());
        let expected: MultilevelBands<Vec<usize>> = parse(&case["shapes"]);
        assert_eq!(shapes.unwrap(), expected, "{}", a.what);
        assert_eq!(
            wavedecn_size(&expected) as u64,
            case["size"].as_u64().unwrap()
        );
    }
    forward.report("wavedecn");
    inverse.report("waverecn");
    assert!(forward.worst < 1e-14, "{}", forward.worst);
    assert!(inverse.worst < 5e-12, "{}", inverse.worst);

    let x: NdArray = parse(&reference["inputs"]["odd2b"]);
    assert!(wavedecn(&x, &HAAR, &SYMMETRIC, Some(1), Some(&[0, 0])).is_err());
    assert!(wavedecn(&x, &HAAR, &SYMMETRIC, Some(1), Some(&[])).is_err());
    let coeffs = wavedecn(&x, &HAAR, &SYMMETRIC, Some(2), None).unwrap();
    let mut swapped = coeffs.clone();
    swapped.details.swap(0, 1);
    assert!(waverecn(&swapped, &HAAR, &SYMMETRIC, None).is_err());
    assert!(waverecn(&coeffs, &HAAR, &SYMMETRIC, Some(&[0])).is_err());
}

#[test]
fn wavedec2_and_waverec2_match_reference() {
    let reference = reference();
    let (mut forward, mut inverse) = (Tally::default(), Tally::default());
    for case in reference["wavedec2"].as_array().unwrap() {
        let x = input(&reference, case);
        let a = arguments(case);
        let level: Option<usize> = parse(&case["level"]);
        let axes = pair(a.axes.as_ref());
        let ours = wavedec2(&x, &a.wavelets, &a.modes, level, axes).expect(&a.what);
        let theirs: Wavedec2 = parse(&case["coeffs"]);
        forward.array(&ours.approximation, &theirs.approximation, &a.what);
        assert_eq!(ours.details.len(), theirs.details.len(), "{}", a.what);
        for (a_level, b_level) in ours.details.iter().zip(&theirs.details) {
            forward.detail2(a_level, b_level, &a.what);
        }
        let back = waverec2(&theirs, &a.wavelets, &a.modes, axes).expect(&a.what);
        inverse.array(&back, &parse(&case["reconstructed"]), &a.what);
        inverse.leading(&back, &x, &a.what);
        // The n-dimensional form of the same coefficients inverts identically.
        let general: MultilevelBands<NdArray> = theirs.clone().into();
        let axes: Vec<usize> = axes.map_or_else(|| vec![x.ndim() - 2, x.ndim() - 1], Vec::from);
        let same = waverecn(&general, &a.wavelets, &a.modes, Some(&axes)).unwrap();
        assert_eq!(same, back, "{}", a.what);
        assert_eq!(Wavedec2::try_from(general).unwrap(), theirs);
    }
    forward.report("wavedec2");
    inverse.report("waverec2");
    assert!(forward.worst < 1e-14, "{}", forward.worst);
    assert!(inverse.worst < 1e-14, "{}", inverse.worst);
    let line = NdArray::new(vec![6], vec![1.0; 6]).unwrap();
    assert!(wavedec2(&line, &HAAR, &SYMMETRIC, None, None).is_err());
    let x: NdArray = parse(&reference["inputs"]["odd2b"]);
    assert!(wavedec2(&x, &HAAR, &SYMMETRIC, None, Some([1, 1])).is_err());

    // A one-dimensional array transforms as the one-dimensional functions do.
    let signal: NdArray = parse(&reference["inputs"]["line"]);
    let db2 = DwtWavelet::Daubechies(2);
    let flat = wavedec(signal.values(), db2, Some(1), DwtMode::Smooth).unwrap();
    let general = wavedecn(&signal, &[db2], &[DwtMode::Smooth], Some(1), None).unwrap();
    assert_eq!(MultilevelBands::try_from(flat.clone()).unwrap(), general);
    assert_eq!(WaveletCoefficients::try_from(general).unwrap(), flat);
}

#[test]
fn coefficient_packing_matches_reference() {
    let reference = reference();
    let cases = reference["wavedecn"].as_array().unwrap();
    for packing in reference["packing"].as_array().unwrap() {
        let case = &cases[packing["case"].as_u64().unwrap() as usize];
        let coeffs: MultilevelBands<NdArray> = parse(&case["coeffs"]);
        let padding: Option<f64> = parse(&packing["padding"]);
        let axes: Option<Vec<usize>> = parse(&packing["axes"]);
        let what = format!("case {} padding {padding:?}", packing["case"]);
        let (array, slices) = coeffs_to_array(&coeffs, padding, axes.as_deref()).expect(&what);
        let expected: NdArray = parse(&packing["array"]);
        assert_eq!(array, expected, "{what}");
        let expected: MultilevelBands<Vec<Range<usize>>> = parse(&packing["slices"]);
        assert_eq!(slices, expected, "{what}");
        assert_eq!(array_to_coeffs(&array, &slices).unwrap(), coeffs, "{what}");

        let (values, ravel_slices, shapes) = ravel_coeffs(&coeffs);
        let expected: MultilevelBands<Range<usize>> = parse(&packing["ravel_slices"]);
        assert_eq!(ravel_slices, expected, "{what}");
        assert_eq!(values.len() as u64, packing["ravel_size"].as_u64().unwrap());
        assert_eq!(values.len(), wavedecn_size(&shapes));
        let head: Vec<f64> = parse(&packing["ravel_head"]);
        assert_eq!(&values[..head.len()], head, "{what}");
        let sum: f64 = values.iter().map(|value| value.abs()).sum();
        let expected = packing["ravel_sum"].as_f64().unwrap();
        assert!((sum - expected).abs() < 1e-9 * expected, "{what}");
        let back = unravel_coeffs(&values, &ravel_slices, &shapes).unwrap();
        assert_eq!(back, coeffs, "{what}");
        assert!(unravel_coeffs(&values[1..], &ravel_slices, &shapes).is_err());
    }
    // Symmetric bands overlap the corner blocks, so they cannot pack tightly.
    let loose: MultilevelBands<NdArray> = parse(&cases[0]["coeffs"]);
    assert!(coeffs_to_array(&loose, None, None).is_err());
    assert!(coeffs_to_array(&loose, Some(0.0), Some(&[0])).is_err());
    // For a transform along two of three axes, specify which two.
    let subset: MultilevelBands<NdArray> = parse(&cases[11]["coeffs"]);
    assert!(coeffs_to_array(&subset, Some(0.0), None).is_err());
}

#[test]
fn swtn_and_iswtn_match_reference() {
    let reference = reference();
    let (mut forward, mut inverse) = (Tally::default(), Tally::default());
    for case in reference["swtn"].as_array().unwrap() {
        let x = input(&reference, case);
        let a = arguments(case);
        let options: SwtOptions = parse(&case["options"]);
        let what = format!("{} {options:?}", a.what);
        let axes = a.axes.as_deref();
        let ours = swtn(&x, &a.wavelets, axes, &options).expect(&what);
        let theirs: Vec<NdBands> = parse(&case["levels"]);
        assert_eq!(ours.len(), theirs.len(), "{what}");
        for (ours, theirs) in ours.iter().zip(&theirs) {
            forward.bands(ours, theirs, &what);
        }
        if !case["iswtn"].is_null() {
            let back = iswtn(&theirs, &a.wavelets, axes, options.norm).expect(&what);
            inverse.array(&back, &parse(&case["iswtn"]), &what);
            inverse.array(&back, &x, &what);
        }
        if options.trim_approx {
            let listed = MultilevelBands::try_from(theirs.clone()).unwrap();
            assert_eq!(Vec::<NdBands>::from(listed), theirs, "{what}");
        }
    }
    for case in reference["swt2"].as_array().unwrap() {
        let x = input(&reference, case);
        let a = arguments(case);
        let options: SwtOptions = parse(&case["options"]);
        let what = format!("swt2 {} {options:?}", a.what);
        let axes = pair(a.axes.as_ref());
        let ours = swt2(&x, &a.wavelets, axes, &options).expect(&what);
        let theirs: Vec<Swt2Level> = parse(&case["levels"]);
        assert_eq!(ours.len(), theirs.len(), "{what}");
        for (ours, theirs) in ours.iter().zip(&theirs) {
            assert_eq!(ours.approximation.is_some(), theirs.approximation.is_some());
            if let (Some(ours), Some(theirs)) = (&ours.approximation, &theirs.approximation) {
                forward.array(ours, theirs, &what);
            }
            forward.detail2(&ours.details, &theirs.details, &what);
        }
        let back = iswt2(&theirs, &a.wavelets, axes, options.norm).expect(&what);
        inverse.array(&back, &parse(&case["iswt2"]), &what);
        inverse.array(&back, &x, &what);
    }
    forward.report("swtn and swt2");
    inverse.report("iswtn and iswt2");
    assert!(forward.worst < 1e-14, "{}", forward.worst);
    assert!(inverse.worst < 5e-12, "{}", inverse.worst);

    let even: NdArray = parse(&reference["inputs"]["even2"]);
    let odd: NdArray = parse(&reference["inputs"]["odd2"]);
    let options = |level| SwtOptions {
        level,
        ..SwtOptions::default()
    };
    assert!(swtn(&odd, &HAAR, None, &options(Some(1))).is_err());
    assert!(swtn(&even, &HAAR, None, &options(Some(3))).is_err());
    assert!(swtn(&even, &HAAR, Some(&[0, 0]), &options(Some(1))).is_err());
    // Without a level, the transform takes the deepest level that both axes support, here two
    // for 8 and 12 samples.
    assert_eq!(swtn(&even, &HAAR, None, &options(None)).unwrap().len(), 2);
    let levels = swtn(&even, &HAAR, None, &options(Some(1))).unwrap();
    assert!(iswtn(&levels, &HAAR, Some(&[0]), false).is_err());
    assert!(iswtn(&[], &HAAR, None, false).is_err());
}

#[test]
fn fswavedecn_and_fswaverecn_match_reference() {
    let reference = reference();
    let (mut forward, mut inverse) = (Tally::default(), Tally::default());
    for case in reference["fswavedecn"].as_array().unwrap() {
        let x = input(&reference, case);
        let a = arguments(case);
        let levels: Vec<Option<usize>> = parse(&case["levels"]);
        let axes = a.axes.as_deref();
        let ours = fswavedecn(&x, &a.wavelets, &a.modes, &levels, axes).expect(&a.what);
        let coeffs: NdArray = parse(&case["coeffs"]);
        forward.array(&ours.coeffs, &coeffs, &a.what);
        let slices: Vec<Vec<Range<usize>>> = parse(&case["coeff_slices"]);
        assert_eq!(ours.coeff_slices, slices, "{}", a.what);
        let result_levels: Vec<usize> = parse(&case["result_levels"]);
        assert_eq!(ours.levels(), result_levels, "{}", a.what);
        let keys: Vec<Vec<usize>> = parse(&case["detail_keys"]);
        assert_eq!(ours.detail_keys(), keys, "{}", a.what);
        let theirs = SeparableCoefficients {
            coeffs,
            ..ours.clone()
        };
        for pick in case["picks"].as_array().unwrap() {
            let at: Vec<usize> = parse(&pick["levels"]);
            let band: NdArray = parse(&pick["band"]);
            assert_eq!(theirs.band(&at).unwrap(), band, "{}", a.what);
            let mut changed = theirs.clone();
            changed.set_band(&at, &band).unwrap();
            assert_eq!(changed, theirs);
        }
        let approx: NdArray = parse(&case["approx"]);
        assert_eq!(theirs.approx().unwrap(), approx, "{}", a.what);
        let back = fswaverecn(&theirs).expect(&a.what);
        inverse.array(&back, &parse(&case["reconstructed"]), &a.what);
        inverse.leading(&back, &x, &a.what);
        assert!(theirs.band(&vec![9; theirs.axes.len()]).is_err());
    }
    forward.report("fswavedecn");
    inverse.report("fswaverecn");
    assert!(forward.worst < 1e-14, "{}", forward.worst);
    assert!(inverse.worst < 5e-12, "{}", inverse.worst);
    let x: NdArray = parse(&reference["inputs"]["odd2b"]);
    assert!(fswavedecn(&x, &HAAR, &SYMMETRIC, &[None], Some(&[0, 0])).is_err());
    assert!(fswavedecn(&x, &HAAR, &SYMMETRIC, &[None; 3], None).is_err());
}

#[test]
fn wavelet_packets_of_arrays_match_reference() {
    let reference = reference();
    let (mut forward, mut inverse) = (Tally::default(), Tally::default());
    for case in reference["packets2d"].as_array().unwrap() {
        let x = input(&reference, case);
        let wavelet: DwtWavelet = parse(&case["wavelet"]);
        let modes: Vec<DwtMode> = parse(&case["modes"]);
        let axes: Option<Vec<usize>> = parse(&case["axes"]);
        let axes = pair(axes.as_ref());
        let level: Option<usize> = parse(&case["level"]);
        let depth = case["depth"].as_u64().unwrap() as usize;
        let what = format!("2D {wavelet:?} {modes:?} {axes:?} level {level:?}");
        let natural = PacketOrder::Natural;
        let ours = wavelet_packet_level_2d(&x, wavelet, &modes, axes, level, natural).expect(&what);
        let theirs: Vec<WaveletPacketNodeNd> = parse(&case["natural"]);
        assert_eq!(ours.len(), theirs.len(), "{what}");
        for (a, b) in ours.iter().zip(&theirs) {
            assert_eq!(a.path, b.path, "{what}");
            forward.array(&a.data, &b.data, &what);
        }
        let freq = PacketOrder::Frequency;
        let ordered = wavelet_packet_level_2d(&x, wavelet, &modes, axes, level, freq).unwrap();
        let ordered: Vec<&str> = ordered.iter().map(|node| node.path.as_str()).collect();
        let freq_paths: Vec<String> = parse(&case["freq_paths"]);
        assert_eq!(ordered, freq_paths, "{what}");
        assert_eq!(wavelet_packet_paths_2d(depth, freq), freq_paths, "{what}");
        let shape = x.shape();
        let back = wavelet_packet_reconstruct_2d(&theirs, wavelet, &modes, axes, shape);
        let back = back.expect(&what);
        inverse.array(&back, &parse(&case["reconstructed"]), &what);
        inverse.array(&back, &x, &what);
        let short = &theirs[1..];
        assert!(wavelet_packet_reconstruct_2d(short, wavelet, &modes, axes, shape).is_err());
        let deeper = Some(depth + 1);
        if level.is_none() {
            assert!(wavelet_packet_level_2d(&x, wavelet, &modes, axes, deeper, natural).is_err());
        }
    }
    let mut reconstructed = 0;
    for case in reference["packetsnd"].as_array().unwrap() {
        let x = input(&reference, case);
        let wavelet: DwtWavelet = parse(&case["wavelet"]);
        let modes: Vec<DwtMode> = parse(&case["modes"]);
        let axes: Option<Vec<usize>> = parse(&case["axes"]);
        let axes = axes.as_deref();
        let level: Option<usize> = parse(&case["level"]);
        let depth = case["depth"].as_u64().unwrap() as usize;
        let what = format!("ND {wavelet:?} {modes:?} {axes:?} level {level:?}");
        let ours = wavelet_packet_level_nd(&x, wavelet, &modes, axes, level).expect(&what);
        let theirs: Vec<WaveletPacketNodeNd> = parse(&case["nodes"]);
        assert_eq!(ours.len(), theirs.len(), "{what}");
        for (a, b) in ours.iter().zip(&theirs) {
            assert_eq!(a.path, b.path, "{what}");
            forward.array(&a.data, &b.data, &what);
        }
        let paths: Vec<&str> = theirs.iter().map(|node| node.path.as_str()).collect();
        let letters = axes.map_or(x.ndim(), <[usize]>::len);
        assert_eq!(wavelet_packet_paths_nd(depth, letters), paths, "{what}");
        let back = wavelet_packet_reconstruct_nd(&theirs, wavelet, &modes, axes, x.shape());
        let back = back.expect(&what);
        // PyWavelets 1.8.0 raises an error where a node needs a cut, so those cases
        // have no reference.
        if !case["reconstructed"].is_null() {
            inverse.array(&back, &parse(&case["reconstructed"]), &what);
            reconstructed += 1;
        }
        inverse.array(&back, &x, &what);
    }
    assert_eq!(reconstructed, RECONSTRUCTED_CASES);
    forward.report("wavelet packets");
    inverse.report("wavelet packet reconstruction");
    assert!(forward.worst < 1e-14, "{}", forward.worst);
    assert!(inverse.worst < 2e-14, "{}", inverse.worst);
}

/// The number of n-dimensional packet cases with a reference reconstruction.
const RECONSTRUCTED_CASES: usize = 1;

#[test]
fn packet_reconstruction_requires_distinct_paths_and_matching_axis_lengths() {
    let x = NdArray::new(vec![5, 3], vec![1.0; 15]).unwrap();
    let axes = Some(&[0][..]);
    let mut nodes = wavelet_packet_level_nd(&x, HAAR[0], &SYMMETRIC, axes, Some(1)).unwrap();
    let rebuild = |nodes: &[WaveletPacketNodeNd], shape: &[usize]| {
        wavelet_packet_reconstruct_nd(nodes, HAAR[0], &SYMMETRIC, axes, shape)
    };
    assert_eq!(rebuild(&nodes, x.shape()).unwrap().shape(), x.shape());
    for shape in [[3, 3], [5, 2], [0, 3], [usize::MAX, 3]] {
        assert!(rebuild(&nodes, &shape).is_err());
    }
    nodes.push(nodes[0].clone());
    assert!(rebuild(&nodes, x.shape()).is_err());
    nodes[1] = nodes[0].clone();
    assert!(rebuild(&nodes[..2], x.shape()).is_err());
}

#[test]
fn mra_of_arrays_matches_reference_and_sums_to_the_input() {
    let reference = reference();
    let (mut parts, mut sums) = (Tally::default(), Tally::default());
    for case in reference["mra2"].as_array().unwrap() {
        let x = input(&reference, case);
        let a = arguments(case);
        let level: Option<usize> = parse(&case["level"]);
        let transform: MraTransformNd = parse(&case["transform"]);
        let what = format!("mra2 {} {transform:?} level {level:?}", a.what);
        let axes = pair(a.axes.as_ref());
        let ours = mra2(&x, &a.wavelets, level, axes, &transform).expect(&what);
        let theirs: Wavedec2 = parse(&case["parts"]);
        parts.array(&ours.approximation, &theirs.approximation, &what);
        assert_eq!(ours.details.len(), theirs.details.len(), "{what}");
        for (a_level, b_level) in ours.details.iter().zip(&theirs.details) {
            parts.detail2(a_level, b_level, &what);
        }
        sums.array(&imra2(&theirs).unwrap(), &x, &what);
    }
    for case in reference["mran"].as_array().unwrap() {
        let x = input(&reference, case);
        let a = arguments(case);
        let level: Option<usize> = parse(&case["level"]);
        let transform: MraTransformNd = parse(&case["transform"]);
        let what = format!("mran {} {transform:?} level {level:?}", a.what);
        let ours = mran(&x, &a.wavelets, level, a.axes.as_deref(), &transform).expect(&what);
        let theirs: MultilevelBands<NdArray> = parse(&case["parts"]);
        parts.multilevel(&ours, &theirs, &what);
        sums.array(&imran(&theirs).unwrap(), &x, &what);
    }
    parts.report("mra2 and mran");
    sums.report("imra2 and imran");
    assert!(parts.worst < 1e-14, "{}", parts.worst);
    assert!(sums.worst < 2e-14, "{}", sums.worst);
    let mut uneven: BTreeMap<String, NdArray> = BTreeMap::new();
    uneven.insert("d".to_owned(), NdArray::new(vec![3], vec![0.0; 3]).unwrap());
    let uneven = MultilevelBands {
        approximation: NdArray::new(vec![2], vec![0.0; 2]).unwrap(),
        details: vec![uneven],
    };
    assert!(imran(&uneven).is_err());
}
