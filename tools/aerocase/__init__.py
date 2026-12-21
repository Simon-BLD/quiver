"""aerocase: generic aeroelastic case definition (schema aeroelastic-case/1.0), validation and diagnostics (M9.1).

Started in M9.1 as configuration and validation; since M9.2-M9.5 the package also prepares and runs cases from the
case file (aeroprep, coupling, flutterrun; driven by the GUI in tools/gui and by the example scripts). A
'valid_supported' case means every requested feature exists in verified code. Lives in tools/ (not src/), so changes here need no source revision.
Usage: put <repo>/tools on sys.path, then ``from aerocase import validate``.
"""
SCHEMA_VERSION = "aeroelastic-case/1.0"
