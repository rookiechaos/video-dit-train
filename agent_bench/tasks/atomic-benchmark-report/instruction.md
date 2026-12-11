# Repair benchmark report publication

A video model trainer publishes a JSON report next to each checkpoint. Training can produce missing measurements represented by nonfinite floats. The current writer can also truncate an existing report while writing its replacement, leaving benchmark replay with a partial file.

Repair `/app/benchmark_results.py`. Keep the public `write_json(path: Path, data) -> None` interface and use the Python standard library.

- Write strict UTF-8 JSON with two-space indentation and a trailing newline. Replace `NaN`, positive infinity, and negative infinity with JSON `null` wherever they occur as values, including inside dictionaries, lists, and tuples. Keep supported finite values intact and leave the caller's data unchanged.
- Create missing parent directories. Stage the complete report on the destination filesystem, then publish it with a single atomic replacement at the requested path.
- Let serialization and replacement errors reach the caller. A failed write must preserve any prior report byte for byte, leave a previously absent report absent, and remove staging files.
