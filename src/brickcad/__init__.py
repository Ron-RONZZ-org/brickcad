"""brickcad: an agent-native LEGO CAD."""
import os as _os

# The solvers work on many small matrices. OpenBLAS (the linear algebra under numpy and scipy on Linux and
# Windows) spreads each call over every core and keeps its threads spinning between calls: for systems of a few
# rows that is several times slower than one thread (a drive in the test suite took 36 s against 10 s on a
# 13-core Linux machine) and holds every core busy. This has to be set before numpy is first imported; a value
# the person set stays. (On a Mac numpy uses Apple's Accelerate, which is not affected.)
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")
