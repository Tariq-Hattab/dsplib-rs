// SPDX-FileCopyrightText: 2026 Tariq Hattab
// SPDX-FileContributor: Tariq Hattab
// SPDX-License-Identifier: AGPL-3.0-or-later

//! The method catalog: one entry per filter and smoothing method with the
//! properties it states, and filter requests that parse strictly.

use std::collections::HashSet;

use serde_json::{Value, json};

use dsplib_filter::Window;
use dsplib_filter::catalog::{
    ButterworthMethod, Cascade, FILTER_METHODS, Fact, Filter, FilterDefaults, FilterLength,
    FilterMethod, FilterType, ImpulseResponse, ImpulseResponseLength, Padding, Phase,
    SMOOTH_METHODS, Step, Structure, WindowBasedMethod,
};

const FILTER_NAMES: [&str; 10] = [
    "windowBased",
    "frequencySampling",
    "equiripple",
    "leastSquares",
    "butterworth",
    "chebyshev1",
    "chebyshev2",
    "elliptic",
    "bessel",
    "coefficients",
];
const SMOOTH_NAMES: [&str; 3] = ["movingAverage", "savitzkyGolay", "median"];

#[test]
fn one_entry_per_method_with_unique_names() {
    for (table, step, expected) in [
        (FILTER_METHODS, Step::Filter, &FILTER_NAMES[..]),
        (SMOOTH_METHODS, Step::Smooth, &SMOOTH_NAMES[..]),
    ] {
        let names: Vec<&str> = table.iter().map(|entry| entry.facts().method).collect();
        assert_eq!(names, expected);
        assert_eq!(
            names.iter().collect::<HashSet<_>>().len(),
            names.len(),
            "method names repeat"
        );
        for entry in table {
            assert_eq!(entry.facts().step, step, "{}", entry.facts().method);
        }
    }
}

/// The impulse response, structure, cascade, impulse response length and
/// filter types of each method.
#[test]
fn each_entry_states_the_facts_of_its_method() {
    use Cascade::{AppendSections, ConvolveCoefficients};
    use ImpulseResponse::{Finite, Infinite};
    use ImpulseResponseLength::{Effective, FilterOrder, HalfLength};
    use Structure::{CascadeForm, DirectForm};
    let edges = [
        FilterType::Lowpass,
        FilterType::Highpass,
        FilterType::Bandpass,
        FilterType::Bandstop,
    ];
    let every: Vec<FilterType> = FilterType::ALL.to_vec();
    let finite = (Finite, DirectForm, ConvolveCoefficients, FilterOrder);
    let infinite = (Infinite, CascadeForm, AppendSections, Effective);
    let expected = [
        ("windowBased", finite, edges.to_vec()),
        ("frequencySampling", finite, every.clone()),
        ("equiripple", finite, every.clone()),
        ("leastSquares", finite, every.clone()),
        ("butterworth", infinite, edges.to_vec()),
        ("chebyshev1", infinite, edges.to_vec()),
        ("chebyshev2", infinite, edges.to_vec()),
        ("elliptic", infinite, edges.to_vec()),
        ("bessel", infinite, edges.to_vec()),
        ("coefficients", infinite, every.clone()),
        ("movingAverage", finite, Vec::new()),
        ("savitzkyGolay", finite, Vec::new()),
        (
            "median",
            (
                ImpulseResponse::None,
                Structure::None,
                Cascade::None,
                HalfLength,
            ),
            Vec::new(),
        ),
    ];
    let entries: Vec<_> = FILTER_METHODS.iter().chain(SMOOTH_METHODS).collect();
    assert_eq!(entries.len(), expected.len());
    for (entry, (method, (impulse, structure, cascade, length), types)) in
        entries.into_iter().zip(expected)
    {
        let facts = entry.facts();
        assert_eq!(facts.method, method);
        assert_eq!(facts.impulse_response, Fact::Value(impulse), "{method}");
        assert_eq!(facts.structure, Fact::Value(structure), "{method}");
        assert_eq!(facts.cascade, Fact::Value(cascade), "{method}");
        assert_eq!(
            facts.impulse_response_length,
            Fact::Value(length),
            "{method}"
        );
        assert_eq!(facts.filter_types, types, "{method}");
        assert_eq!(facts.linear, method != "median", "{method}");
        assert!(facts.time_invariant, "{method}");
        assert_eq!(facts.streams, method != "median", "{method}");
        let phases: &[Phase] = match (facts.step, impulse) {
            (Step::Smooth, _) => &[Phase::Zero],
            (_, Infinite) => &[Phase::ZeroDouble, Phase::Causal],
            _ => &[
                Phase::Zero,
                Phase::ZeroDouble,
                Phase::Minimum,
                Phase::MinimumHalf,
                Phase::Causal,
            ],
        };
        assert_eq!(facts.phases, phases, "{method}");
        assert!(
            !facts.summary.is_empty() && !facts.citation.is_empty(),
            "{method}"
        );
        assert!(facts.checks.is_empty(), "{method}");
    }
}

/// Two complete filter requests in JSON.
#[test]
fn example_requests_deserialize() {
    let bandpass: Filter = serde_json::from_value(json!({
        "type": "bandpass",
        "passbandEdges": [1.0, 100.0],
        "transitionBandwidths": [1.0, 25.0],
        "method": { "windowBased": { "window": "hamming", "filterLength": "auto" } },
        "phase": "zero"
    }))
    .unwrap();
    let Filter::Bandpass(bandpass) = bandpass else {
        panic!("a band-pass filter")
    };
    assert_eq!(bandpass.passband_edges, Some([1.0, 100.0]));
    assert_eq!(bandpass.transition_bandwidths, Some([1.0, 25.0]));
    assert_eq!(
        bandpass.method,
        Some(FilterMethod::WindowBased(WindowBasedMethod {
            window: Window::Hamming,
            filter_length: FilterLength::Auto,
        }))
    );
    assert_eq!(bandpass.phase, Some(Phase::Zero));
    assert_eq!(bandpass.padding, None);

    let highpass: Filter = serde_json::from_value(json!({
        "type": "highpass",
        "halfPowerFrequency": 1.0,
        "method": { "butterworth": { "filterOrder": 4 } },
        "phase": "zeroDouble"
    }))
    .unwrap();
    let Filter::Highpass(highpass) = highpass else {
        panic!("a high-pass filter")
    };
    assert_eq!(highpass.half_power_frequency, Some(1.0));
    assert_eq!(
        highpass.method,
        Some(FilterMethod::Butterworth(ButterworthMethod {
            filter_order: Some(4)
        }))
    );
    assert_eq!(highpass.phase, Some(Phase::ZeroDouble));

    // A window with settings has one key, the window name.
    let kaiser: Window = serde_json::from_value(json!({ "kaiser": { "beta": 5.0 } })).unwrap();
    assert_eq!(kaiser, Window::Kaiser { beta: 5.0 });
    assert_eq!(
        serde_json::to_value(kaiser).unwrap(),
        json!({ "kaiser": { "beta": 5.0 } })
    );
    assert_eq!(
        serde_json::to_value(Window::Hamming).unwrap(),
        json!("hamming")
    );
}

#[test]
fn window_names_and_defaults_serialize_in_full_words() {
    for (window, written) in [
        (
            Window::Gaussian {
                standard_deviation: 4.2,
            },
            json!({ "gaussian": { "standardDeviation": 4.2 } }),
        ),
        (
            Window::Chebyshev {
                attenuation_db: 80.0,
            },
            json!({ "chebyshev": { "sidelobeAttenuation": 80.0 } }),
        ),
        (
            Window::Taylor {
                sidelobes: 4,
                sidelobe_db: 30.0,
                normalize: true,
            },
            json!({ "taylor": { "nearSidelobes": 4, "sidelobeLevel": 30.0, "normalize": true } }),
        ),
        (Window::BlackmanHarris, json!("blackmanHarris")),
        (
            Window::KaiserBesselDerived { beta: 4.0 },
            json!({ "kaiserBesselDerived": { "beta": 4.0 } }),
        ),
    ] {
        assert_eq!(serde_json::to_value(window).unwrap(), written);
        assert_eq!(serde_json::from_value::<Window>(written).unwrap(), window);
    }
    // A window that leaves out its settings takes the defaults.
    assert_eq!(
        serde_json::from_value::<Window>(json!({ "tukey": {} })).unwrap(),
        Window::Tukey { alpha: 0.5 }
    );
}

#[test]
fn unknown_keys_are_rejected() {
    let base = json!({
        "type": "lowpass",
        "passbandEdge": 40.0,
        "method": { "windowBased": { "window": { "kaiser": { "beta": 8.6 } } } },
        "padding": { "constant": { "value": 0.0 } }
    });
    serde_json::from_value::<Filter>(base.clone()).unwrap();
    for (pointer, key) in [
        ("", "cutoff"),
        ("/method/windowBased", "order"),
        ("/method/windowBased/window/kaiser", "shape"),
        ("/padding/constant", "fill"),
    ] {
        let mut request = base.clone();
        request.pointer_mut(pointer).unwrap()[key] = json!(1);
        let error = serde_json::from_value::<Filter>(request).unwrap_err();
        assert!(error.to_string().contains(key), "{pointer}: {error}");
    }
    // A second method key, an unknown filter type and an unknown method fail.
    let mut two = base.clone();
    two["method"]["butterworth"] = json!({});
    serde_json::from_value::<Filter>(two).unwrap_err();
    let mut notch = base.clone();
    notch["type"] = json!("notch");
    serde_json::from_value::<Filter>(notch).unwrap_err();
    let mut resonator = base;
    resonator["method"] = json!({ "resonator": {} });
    serde_json::from_value::<Filter>(resonator).unwrap_err();
}

#[test]
fn each_filter_type_has_defaults_that_complete_a_request() {
    let types: Vec<Value> = FilterType::ALL
        .iter()
        .map(|filter_type| serde_json::to_value(filter_type).unwrap())
        .collect();
    assert_eq!(
        types,
        ["lowpass", "highpass", "bandpass", "bandstop", "multiband"]
    );
    for filter_type in FilterType::ALL {
        let defaults = filter_type.defaults();
        assert_eq!(defaults.phase, Phase::Zero);
        assert_eq!(defaults.padding, Padding::ReflectLimited);
        let written = serde_json::to_value(&defaults).unwrap();
        assert_eq!(
            serde_json::from_value::<FilterDefaults>(written.clone()).unwrap(),
            defaults
        );
        // The filter type and its band edges complete a request that uses the default settings.
        let mut request = written;
        request["type"] = serde_json::to_value(filter_type).unwrap();
        let band = match filter_type {
            FilterType::Lowpass | FilterType::Highpass => json!({ "passbandEdge": 40.0 }),
            FilterType::Multiband => json!({
                "frequencies": [0.0, 30.0, 40.0, 250.0], "amplitudes": [1.0, 1.0, 0.0, 0.0]
            }),
            _ => json!({ "passbandEdges": [1.0, 40.0] }),
        };
        for (key, value) in band.as_object().unwrap() {
            request[key] = value.clone();
        }
        serde_json::from_value::<Filter>(request).unwrap();
    }
    assert_eq!(
        serde_json::to_value(FilterType::Bandpass.defaults()).unwrap(),
        json!({
            "method": { "windowBased": { "window": "hamming", "filterLength": "auto" } },
            "phase": "zero",
            "padding": "reflectLimited"
        })
    );
}

#[cfg(feature = "schemars")]
mod schema {
    use super::*;
    use dsplib_filter::catalog::{catalog_entries, filter_types};

    /// Checks `instance` against `schema`, a draft 7 schema or part of one.
    fn assert_valid(schema: &Value, instance: &Value, what: &str) {
        let validator = jsonschema::draft7::new(schema).expect("the schema compiles");
        let errors: Vec<String> = validator
            .iter_errors(instance)
            .map(|error| error.to_string())
            .collect();
        assert!(errors.is_empty(), "{what}: {errors:?}");
    }

    /// One settings object per method.
    fn example(method: &str) -> Value {
        match method {
            "windowBased" => {
                json!({ "window": { "kaiser": { "beta": 8.6 } }, "filterLength": "auto" })
            }
            "frequencySampling" => json!({
                "window": "hann", "filterLength": { "taps": 201 }, "antisymmetric": false,
                "gridPoints": 513
            }),
            "equiripple" => json!({ "filterOrder": 100, "weights": [1.0, 10.0] }),
            "leastSquares" => json!({ "filterOrder": 100, "weights": [1.0, 1.0] }),
            "butterworth" | "elliptic" => json!({ "filterOrder": 4 }),
            "chebyshev1" => json!({ "filterOrder": 6 }),
            "chebyshev2" => json!({}),
            "bessel" => json!({ "filterOrder": 4, "norm": "phase" }),
            "coefficients" => json!({
                "sections": [[1.0, 2.0, 1.0, 1.0, -0.5, 0.25]], "samplingFrequency": 1000.0
            }),
            "movingAverage" => json!({ "length": 16.667 }),
            "savitzkyGolay" => json!({ "length": 11, "polynomialOrder": 3 }),
            "median" => json!({ "length": 5, "middle": "upper" }),
            other => panic!("no example for {other}"),
        }
    }

    #[test]
    fn each_parameters_schema_takes_its_example_and_defaults() {
        for table in [FILTER_METHODS, SMOOTH_METHODS] {
            let catalog = catalog_entries(table).unwrap();
            assert_eq!(catalog.len(), table.len());
            for entry in &catalog {
                let method = entry.facts.method;
                assert_eq!(
                    entry.parameters["$schema"], "http://json-schema.org/draft-07/schema#",
                    "{method}"
                );
                assert_valid(&entry.parameters, &example(method), method);
                let mut unknown = example(method);
                unknown["unknownKey"] = json!(1);
                let validator = jsonschema::validator_for(&entry.parameters).unwrap();
                assert!(!validator.is_valid(&unknown), "{method} takes unknown keys");
                let properties = entry.parameters["properties"].as_object().unwrap();
                for (name, property) in properties {
                    if let Some(default) = property.get("default") {
                        assert_valid(property, default, &format!("{method}.{name} default"));
                    }
                }
            }
        }
    }

    #[test]
    fn each_filter_type_schema_takes_its_defaults() {
        let entries = filter_types().unwrap();
        assert_eq!(entries.len(), FilterType::ALL.len());
        let methods = catalog_entries(FILTER_METHODS).unwrap();
        for entry in &entries {
            let defaults = serde_json::to_value(&entry.defaults).unwrap();
            // Each default fits its own key of the filter type's schema.
            for (key, value) in defaults.as_object().unwrap() {
                assert_valid(
                    &entry.parameters["properties"][key],
                    value,
                    &format!("{:?}.{key}", entry.filter_type),
                );
            }
            // The default method's settings fit that method's own schema.
            let (name, settings) = defaults["method"]
                .as_object()
                .unwrap()
                .iter()
                .next()
                .unwrap();
            let method = methods
                .iter()
                .find(|method| method.facts.method == name)
                .unwrap();
            assert!(
                method.facts.filter_types.contains(&entry.filter_type),
                "{name} doesn't design {:?}",
                entry.filter_type
            );
            assert_valid(&method.parameters, settings, name);
        }
    }

    /// The keys of the JSON object `value`, sorted.
    fn keys(value: &Value) -> Vec<&str> {
        let mut keys: Vec<&str> = value
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        keys
    }

    #[test]
    fn the_catalog_serializes_with_camel_case_keys() {
        let entry = serde_json::to_value(&catalog_entries(FILTER_METHODS).unwrap()[0]).unwrap();
        let mut expected = [
            "step",
            "method",
            "summary",
            "citation",
            "impulseResponse",
            "structure",
            "cascade",
            "impulseResponseLength",
            "linear",
            "timeInvariant",
            "filterTypes",
            "phases",
            "streams",
            "checks",
            "parameters",
        ];
        expected.sort_unstable();
        assert_eq!(keys(&entry), expected);
        let filter_type = serde_json::to_value(&filter_types().unwrap()[2]).unwrap();
        assert_eq!(
            keys(&filter_type),
            ["defaults", "parameters", "summary", "type"]
        );
        assert_eq!(filter_type["type"], "bandpass");
    }
}
