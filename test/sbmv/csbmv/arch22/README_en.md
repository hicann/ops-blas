# CSBMV arch22 Test Gate

`csbmv_test.csv` retains reproducible functional cases, including block boundary scales, negative strides, and large-stride success paths. Running the following scripts retains machine-readable gate results after device testing:

```bash
python3 run_self_test.py --log csbmv_test.log
python3 run_memcheck.py --log csbmv_memcheck.log
```

You can also hand the test command to the memcheck wrapper:

```bash
python3 run_memcheck.py -- mssanitizer --tool=memcheck ./csbmv_test
```

The scripts generate `summary.json` and `memcheck_summary.json` respectively. The former checks case counts, boundary scales, large-stride cases, and the accuracy records in the log; the latter checks the exit status and `WARNING`/`ERROR` diagnostics of the external memcheck command.
