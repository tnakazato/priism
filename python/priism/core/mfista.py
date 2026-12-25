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

import logging

import numpy as np

from . import pysparseimagingnufft
from . import sparseimagingfft
from . import sparseimagingnufft


logger = logging.getLogger(__name__)


class MfistaSolverBase:
    """
    Solver for sparse modeling using MFISTA algorithm
    """
    def __init__(self, mfistaparam):
        """
        Constructor
        """
        self.mfistaparam = mfistaparam
        self.initialimage = None

    def __from_param(self, name, default_value=None):
        if hasattr(self, 'mfistaparam'):
            return getattr(self.mfistaparam, name, default_value)
        else:
            return None

    @property
    def l1(self):
        return self.__from_param('l1')

    @property
    def ltsv(self):
        return self.__from_param('ltsv')

    @property
    def maxiter(self):
        return self.__from_param('maxiter')

    @property
    def eps(self):
        return self.__from_param('eps')

    @property
    def clean_box(self):
        return self.__from_param('clean_box')

    @property
    def box_flag(self):
        return 0 if self.clean_box is None else 1

    @property
    def nonnegative(self):
        return self.__from_param('nonnegative', True)

    @property
    def nthreads(self):
        return self.__from_param('nthreads', 1)

    def solve(self, grid_data):
        """
        Given complex visibility data, find the best image
        under the condition of

            min{sum[(Fxi - yi)^2] + L1 |xi| + Ltsv TSV(x)}

        Solve the problem using MFISTA algorithm.
        """
        raise NotImplementedError('solve method shold be defined in each subclass.')


class MfistaSolverTemplate(MfistaSolverBase):
    """
    Template class for sparse modeling solver.
    """
    Executor = None

    def __init__(self, mfistaparam):
        """
        Constructor
        """
        super().__init__(mfistaparam)

    def solve(self, visibility, imageparam, storeinitialimage=True, overwriteinitialimage=False):
        """
        Given complex visibility data, find the best image
        under the condition of

            min{sum[(Fxi - yi)^2] + L1 |xi| + Ltsv TSV(x)}

        Solve the problem using MFISTA algorithm.

        visibility -- visibility data
        imageparam -- image parameter
        """
        assert self.Executor is not None

        # TODO: nonnegative must be specified by the user
        executor = self.Executor(lambda_L1=self.l1,
                                 lambda_TSV=self.ltsv,
                                 nonnegative=self.nonnegative)
        inputs = executor.Inputs.from_visibility_working_set(visibility,
                                                             imageparam)

        run_kwargs = dict(initialimage=self.initialimage,
                          maxiter=self.maxiter, eps=self.eps, cl_box=self.clean_box)
        if self.Executor is pysparseimagingnufft.SparseImagingExecutor:
            # nthreads is only meaningful for the pure-Python (finufft-based)
            # executor; the C++/ctypes executors don't accept it. Once the
            # C++ solver options are removed this branch can go away.
            run_kwargs['nthreads'] = self.nthreads
        result = executor.run(inputs, **run_kwargs)

        # keep output image as an initial image to next run if necessary
        if storeinitialimage:
            if self.initialimage is None or overwriteinitialimage:
                self.initialimage = result.xout.copy()

        # normalize resulting image
        self.normalize_result(inputs, result)

        image = result.image
        # add degenerate axis (polarization and spectral)
        image = image.reshape((image.shape[0], image.shape[1], 1, 1))

        return image

    def normalize_result(self, vis_data, image_data):
        """
        Normalize resulting image. Do nothing by default.

        vis_data -- input visiblity as the form of SparseImagingInputs
        image_data -- output image as the form of SparseImagingResults
        """
        pass


class SakuraSolver(MfistaSolverBase):
    def __init__(self, mfistaparam):
        super().__init__(mfistaparam)

    def solve(self, grid_data):
        """
        Given complex visibility data, find the best image
        under the condition of

            min{sum[(Fxi - yi)^2] + L1 |xi| + Ltsv TSV(x)}

        Solve the problem using MFISTA algorithm.
        """
        import priism.external.sakura as sakura
        image_shape = grid_data.shape
        image_data = sakura.empty_aligned(image_shape, dtype=np.float64)
        sakura.solvemfista(self.l1, self.ltsqv, grid_data, image_data)


class MfistaSolverFFT(MfistaSolverTemplate):
    """
    Solver for sparse modeling using MFISTA algorithm with FFT

    This depends on sparseimaging package written by Shiro Ikeda.
    It calls C-function via wrapper class defined in external submodule.
    (priism.core.sparseimagingfft.SparseImagingExecutor)
    """
    Executor = sparseimagingfft.SparseImagingExecutor

    def __init__(self, mfistaparam):
        """
        Constructor
        """
        super().__init__(mfistaparam)

    def normalize_result(self, vis_data, image_data):
        """
        Normalize resulting image. Multiply sqrt(Nx*Ny) to conpensate for
        the difference of normalization strategy of FFT.

        vis_data -- input visiblity as the form of SparseImagingInputs
        image_data -- output image as the form of SparseImagingResults
        """
        nx = image_data.nx
        ny = image_data.ny
        factor = 1.0 / np.sqrt(nx * ny)
        logger.info(f'Normalization factor is {factor}')
        image_data.xout *= factor


class MfistaSolverNUFFT(MfistaSolverTemplate):
    """
    Solver for sparse modeling using MFISTA algorithm with NUFFT

    This depends on sparseimaging package written by Shiro Ikeda.
    It calls C-function via wrapper class defined in external submodule.
    (priism.core.sparseimagingnufft.SparseImagingExecutor)
     """
    Executor = sparseimagingnufft.SparseImagingExecutor

    def __init__(self, mfistaparam):
        """
         Constructor
        """
        super().__init__(mfistaparam)


class PyMfistaSolver(MfistaSolverTemplate):
    """
    Solver for sparse modeling using MFISTA algorithm with NUFFT

    This depends on sparseimaging package written by Shiro Ikeda.
    It calls C-function via wrapper class defined in external submodule.
    (priism.core.sparseimagingnufft.SparseImagingExecutor)
     """
    Executor = pysparseimagingnufft.SparseImagingExecutor

    def __init__(self, mfistaparam):
        """
         Constructor
        """
        super().__init__(mfistaparam)


def SolverFactory(mode: str = 'mfista_fft') -> object:
    match mode:
        case 'pymfista' | 'pymfista_nufft':
            return PyMfistaSolver
        case 'mfista_fft':
            return MfistaSolverFFT
        case 'mfista_nufft':
            return MfistaSolverNUFFT
        case 'sakura':
            return SakuraSolver
        case _:
            raise RuntimeError('Unsupported mode: {}'.format(mode))
