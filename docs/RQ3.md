# RQ3: automatic interoperability across platforms (Paper 1)

## What it does (one command, no manual step)
For every patch: build the source twin (aligned DEM + culverts, bridge decks, road fills with
attributes) -> translate to 5 formats (3D Tiles 1.1, glTF 2.0, OpenUSD, FBX, OBJ) by 2 routes
(A naive, C hydro-aware) -> run the official validators -> read every file back with an
independent reader -> compute 9 checks + cross-format agreement + round trip + size/time.

## Files
- src/hydrotwin/interop/scene.py    source twin from a patch (rq2/<split>/<patch>/)
- src/hydrotwin/interop/writers.py  the translator (routes A and C, 5 formats)
- src/hydrotwin/interop/readers.py  independent readers (trimesh, pygltflib, usd-core, assimp, PROJ)
- src/hydrotwin/interop/metrics.py  the metrics (datum, shape, precision, objects, attributes, inverts, water paths)
- scripts/run_rq3.py                runs everything; writes per_format.csv, per_test.csv, validation.csv, cross_format.csv, roundtrip.csv
- scripts/summarise_rq3.py          check matrix (share of patches passing each check)
- scripts/run_adaptive.py           uniform vs hydro-aware simplification at 2/5/10/25% of vertices
- scripts/geoid_table.py            real NLGEO2018 geoid height per patch (run on the HPC)

## Requirements
Python: numpy scipy pandas rasterio shapely>=2.1 pyproj matplotlib trimesh pygltflib usd-core
System: assimp (apt: assimp-utils, or conda-forge: assimp)
Node >= 18: npm i 3d-tiles-validator   (set RQ3_TOOLS=<folder with node_modules>)
Note: the KAU HPC (CentOS 7, glibc 2.17) cannot run Node 18+, so the validators must run on a PC
or a newer Linux machine. Everything else runs on the HPC.

## Final run (replaces the TEST geoid value 43.0 m)
1. HPC:  conda activate hydrotwin && conda install -c conda-forge proj-data
         python scripts/geoid_table.py --rq2 <results>/rq2 --out geoid_n.csv
2. Then: python scripts/run_rq3.py --rq2 <results>/rq2 --out rq3_out --geoid table:geoid_n.csv --workers 4
         python scripts/summarise_rq3.py --dir rq3_out
         python scripts/run_adaptive.py --rq2 <results>/rq2 --out rq3_out
