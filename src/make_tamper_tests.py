#!/usr/bin/env python3
"""20 adversarial tamper tests verifying check.py rejects every possible invalid
mutation of our P35 submission (format, bounds, exact marginal coverage, speeds,
collisions, non-finite numbers, digit-run limit, unknown keys, missing keys, etc.).
"""
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile

CHECKER = os.environ.get("OPB_P35_CHECKER", "check.py")


def run_check(sub_dir):
    env = dict(os.environ)
    env["RSI_CHECK_PROCS"] = "4"
    res = subprocess.run([sys.executable, "-I", CHECKER, sub_dir],
                         env=env, text=True, capture_output=True)
    last = res.stdout.strip().splitlines()[-1]
    return json.loads(last)


def main(sub_dir):
    base_dir = os.path.abspath(sub_dir)
    n3_src = os.path.join(base_dir, "N3.json")
    with open(n3_src, "r") as f:
        n3_orig = json.load(f)

    # Use a single small valid file (N3) for fast tamper checking!
    def check_mut(name, mut_fn, expect_valid=False, raw_override=None):
        with tempfile.TemporaryDirectory() as td:
            if raw_override is not None:
                with open(os.path.join(td, "N3.json"), "w") as f:
                    f.write(raw_override)
            else:
                obj = copy.deepcopy(n3_orig)
                mut_fn(obj)
                with open(os.path.join(td, "N3.json"), "w") as f:
                    json.dump(obj, f, separators=(",", ":"))
            v = run_check(td)
            ok = (bool(v.get("valid")) == expect_valid)
            status = "PASS" if ok else "FAIL"
            print(f"  [{status}] {name:34s} valid={v.get('valid')} msg={str(v.get('message',''))[:90]}")
            return ok

    tests = [
        ("T01_valid_N3_baseline",        lambda o: None, True, None),
        ("T02_wrong_N_field",            lambda o: o.update({"N": 4}), False, None),
        ("T03_unknown_key",              lambda o: o.update({"extra": 1}), False, None),
        ("T04_missing_key_speed",        lambda o: o.pop("speed"), False, None),
        ("T05_Q_exceeds_2_40",           lambda o: o.update({"Q": 2**40 + 1}), False, None),
        ("T06_T_not_starting_0",         lambda o: o["T"].__setitem__(0, 1), False, None),
        ("T07_T_decreasing",             lambda o: o["T"].__setitem__(2, o["T"][1] - 1), False, None),
        ("T08_R_not_strictly_inc",       lambda o: o["R"].__setitem__(5, o["R"][4]), False, None),
        ("T09_R_negative",               lambda o: o["R"].__setitem__(0, -1e-6), False, None),
        ("T10_R_max_too_small",          lambda o: o.update({"R": [x * 1e-5 for x in o["R"]]}), False, None),
        ("T11_R_exceeds_1e6",            lambda o: o["R"].__setitem__(-1, 1.1e6), False, None),
        ("T12_U_not_ending_Q",           lambda o: o["U"].__setitem__(-1, o["Q"] - 1), False, None),
        ("T13_speed_zero",               lambda o: o["speed"][0].__setitem__(0, 0), False, None),
        ("T14_speed_exceeds_64",         lambda o: o["speed"][0].__setitem__(0, 65), False, None),
        ("T15_marginal_start_shift",     lambda o: o["start"][0].__setitem__(0, o["start"][0][0] + 1), False, None),
        ("T16_marginal_speed_flip_bad",  lambda o: o["speed"][0].__setitem__(0, o["speed"][0][0] * 2), False, None),
        ("T17_dir_too_short",            lambda o: o["dirs"][0].__setitem__(0, [1e-8, 0.0, 0.0]), False, None),
        ("T18_dir_exceeds_1e6",          lambda o: o["dirs"][0].__setitem__(0, [2e6, 0.0, 0.0]), False, None),
        ("T19_40_digit_number",          None, False, '{"N":3,"Q":1' + '0'*45 + '}'),
        ("T20_nan_constant",             None, False, '{"N":3,"Q":1,"T":[0,3],"R":[0.0,NaN],"U":[0,1],"start":[[0,1,2]],"speed":[[1,1,1]],"dirs":[[[1,0,0],[0,1,0],[0,0,1]]]}'),
    ]

    passed = 0
    for name, fn, exp, raw in tests:
        if check_mut(name, fn, exp, raw):
            passed += 1
    print(f"\nTAMPER_RESULT: {passed}/{len(tests)}")
    sys.exit(0 if passed == len(tests) else 1)


if __name__ == "__main__":
    main(sys.argv[1])
