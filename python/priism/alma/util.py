# Copyright (C) 2019-2022
# Inter-University Research Institute Corporation, National Institutes of Natural Sciences
# 2-21-1, Osawa, Mitaka, Tokyo, 181-8588, Japan.
#
# This file is part of PRIISM.
#
# PRIISM is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# PRIISM is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
# You should have received a copy of the GNU General Public License
# along with PRIISM.  If not, see <https://www.gnu.org/licenses/>.
from __future__ import absolute_import

import os
import numpy as np

import priism.external.casa as casa
import priism.core.util as core_util

RandomIndexGenerator = core_util.RandomIndexGenerator


class ImageConfigurationHelper(object):
    @staticmethod
    def get_antenna_diameter(vis):
        """
        Read antenna diameter (DISH_DIAMETER)

        Return antenna diameter in m
        """
        assert os.path.exists(vis)
        antenna_table = os.path.join(vis, 'ANTENNA')
        assert os.path.exists(antenna_table)

        with casa.OpenTableForRead(antenna_table) as tb:
            antenna_diameter = tb.getcol('DISH_DIAMETER')

        return antenna_diameter

    @staticmethod
    def get_observing_frequency(vis):
        """
        Read observing frequency (REF_FREQUENCY)

        Return frequency value in Hz as a dictionary of
        {data_desc_id: frequency}
        """
        assert os.path.exists(vis)
        spectralwindow_table = os.path.join(vis, 'SPECTRAL_WINDOW')
        assert os.path.exists(spectralwindow_table)

        with casa.OpenTableForRead(spectralwindow_table) as tb:
            ref_frequency = tb.getcol('REF_FREQUENCY')

        datadescription_table = os.path.join(vis, 'DATA_DESCRIPTION')
        assert os.path.exists(datadescription_table)

        with casa.OpenTableForRead(datadescription_table) as tb:
            ddid_map = tb.getcol('SPECTRAL_WINDOW_ID')

        observing_frequency = {}
        for (ddid, spwid) in enumerate(ddid_map):
            if spwid >= 0 and spwid < len(ref_frequency):
                observing_frequency[ddid] = ref_frequency[spwid]

        return observing_frequency

    @staticmethod
    def calc_primary_beam(antenna_diameter, frequency):
        """
        calculate antenna primary beam size

        Inputs:
            antenna_diameter -- antenna diameter in m
            frequency -- observing frequency in GHz

        Returns:
            primary beam size in arcsec
        """
        factor = 1.13
        beamsize_in_arcsec = factor * 6.188e4 / antenna_diameter / frequency

        return beamsize_in_arcsec

    @staticmethod
    def suggest_imaging_param(visparam):
        vis = visparam.vis
        msselect = visparam.as_msselection()

        with casa.OpenMS(vis) as ms:
            ms.msselect(msselect, onlyparse=False)
            data = ms.getdata(['uvw', 'data_desc_id', 'antenna1', 'antenna2'])
        uvw = data['uvw']
        ddid = data['data_desc_id']
        antenna1 = data['antenna1']
        antenna2 = data['antenna2']

        observing_frequency = ImageConfigurationHelper.get_observing_frequency(vis)
        antenna_diameter = ImageConfigurationHelper.get_antenna_diameter(vis)

        # maximum antenna primary beam size [arcsec]
        min_freq = min(observing_frequency.values()) * 1e-9 # Hz -> GHz
        min_diameter = min(antenna_diameter)
        primary_beam = ImageConfigurationHelper.calc_primary_beam(min_diameter,
                                                                  min_freq)

        qa = casa.CreateCasaQuantity()
        c = qa.convert(qa.constants('c'), 'm/s')['value']
        nrow = len(ddid)
        umax = 0.0
        vmax = 0.0
        for irow in range(nrow):
            f = observing_frequency[ddid[irow]]
            u = uvw[0, irow] / c * f
            v = uvw[1, irow] / c * f
            umax = max(umax, u)
            vmax = max(vmax, v)

        rad2arcsec = 180.0 / np.pi * 3600.0
        dl = 1.0 / (2 * umax) * rad2arcsec  # rad -> arcsec
        dm = 1.0 / (2 * vmax) * rad2arcsec  # rad -> arcsec

        M = int(np.ceil(primary_beam / dl)) + 12
        N = int(np.ceil(primary_beam / dm)) + 12

        suggested = {'cell': ['{}arcsec'.format(dl), '{}arcsec'.format(dm)],
                     'imsize': [M, N]}

        return suggested


def trial_division(n: int) -> list[int]:
    """Factorize given integer into a list of prime numbers.

    Reference: https://en.wikipedia.org/wiki/Trial_division

    Args:
        n: Integer number

    Returns:
        Factorization result (list of prime numbers).
    """
    if n < 2:
        return []

    factors = []

    m = n
    while m % 2 == 0:
        factors.append(2)
        m //= 2

    p = 3
    while p * p <= m:
        while m % p == 0:
            factors.append(p)
            m //= p
        p += 2

    if m > 1:
        factors.append(m)

    return factors


def suggest_imsize(n: int) -> int:
    """Suggest imaging grid size for faster FFT.

    Suggested number should be a composite number of
    smaller primes, 2, 3, 5, and 7, according to the
    documentation of FFTW library.

    https://www.fftw.org/fftw3_doc/Introduction.html

    Args:
        n: Input number.

    Returns:
        Suggested number.
    """
    factors = trial_division(n)

    if len(factors) == 0:
        return n

    nn = n
    factors2 = factors[:]
    while max(factors2) > 7:
        nn += 1
        factors2 = trial_division(nn)

    return nn
