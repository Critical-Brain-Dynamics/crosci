# This file is part of crosci, licensed under the Academic Public License.
# See LICENSE.txt for more details.
# Changed 2 December 2026 (Simon-Shlomo Poil): window sizes are checked
# (non-empty, integers from 2 to the signal length), sorted and deduplicated
# before the C core; results are returned in the caller's order; the result
# buffer is copied and freed (also on error).

import cython
from cpython cimport array
from libc.stdlib cimport free
import array
import numpy as np

cdef extern from "dfa.h":
    double* dfa(double *seq, long npts, long *rs, int nr, double overlap_perc)

def run_DFA(input,sampling_frequency,overlap,window_sizes):
    input_list = input.tolist()
    window_sizes_list = window_sizes.tolist()
    cdef array.array input_arr = array.array('d',input_list)
    npts = len(input_arr)
    cdef array.array rs_given = array.array('l',window_sizes_list)

    if len(rs_given) == 0:
        raise ValueError("window_sizes is empty: give at least one window size")
    for w in rs_given:
        if w < 2:
            raise ValueError(
                "window sizes must be at least 2 samples (a line fit needs two "
                "points); got %d" % w)
        if w > npts:
            raise ValueError(
                "window size %d is longer than the signal (%d samples)" % (w, npts))

    unique_sorted = sorted(set(rs_given))
    cdef array.array rs = array.array('l',unique_sorted)
    nr = len(rs)

    if overlap:
        overlap_perc = 0.5
    else:
        overlap_perc = 0

    cdef int nrc = nr
    cdef double* res = dfa(input_arr.data.as_doubles,npts,rs.data.as_longs,nr,overlap_perc)
    if res == NULL:
        raise MemoryError("dfa: could not allocate memory")
    try:
        mse_sorted = np.array(<double[:nrc]> res, copy=True)
    finally:
        free(res)

    if list(rs_given) == unique_sorted:
        mse_np = mse_sorted
    else:
        position = {w: i for i, w in enumerate(unique_sorted)}
        mse_np = mse_sorted[[position[w] for w in rs_given]]

    return((window_sizes,mse_np))
