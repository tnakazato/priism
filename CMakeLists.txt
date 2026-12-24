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
cmake_minimum_required(VERSION 3.5)

project(priism)

option(USE_INTEL_COMPILER
       "set ON to use Intel C++ compiler to build sparseimaging"
       OFF)

message(STATUS "CMAKE_BINARY_DIR=${CMAKE_BINARY_DIR}")

# download Eigen
set(_EIGEN3_VERSION "3.3.7")
if(NOT EXISTS "${PROJECT_SOURCE_DIR}/eigen")
  execute_process(
      COMMAND git clone https://gitlab.com/libeigen/eigen.git
      WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
  )
  execute_process(
      COMMAND git checkout ${_EIGEN3_VERSION}
      WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}/eigen
  )
endif()

set(EIGEN3_INCLUDE_DIR ${PROJECT_SOURCE_DIR}/eigen)
# set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -I${EIGEN3_INCLUDE_DIR}")

# download sparseimaging
set(_SPARSEIMAGING_COMMIT_HASH "46268c1c66be33a8b09c2ebe4f59a841e3d3b21e")
if(NOT EXISTS "${PROJECT_SOURCE_DIR}/sparseimaging")
  execute_process(
      COMMAND git clone https://github.com/ikeda46/sparseimaging.git
      WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
  )
  execute_process(
      COMMAND git checkout ${_SPARSEIMAGING_COMMIT_HASH}
      WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}/sparseimaging
  )
endif()

# find FFTW3
set(FFTW3_ROOT "" CACHE PATH "FFTW3 install prefix")

find_path(FFTW3_INCLUDE_DIR
  NAMES fftw3.h
  PATHS ${FFTW3_ROOT}/include /opt/homebrew/include /usr/local/include /usr/include
)

find_library(FFTW3_LIBRARY
  NAMES fftw3
  PATHS ${FFTW3_ROOT}/lib /opt/homebrew/lib /usr/local/lib /usr/lib
)

if(NOT FFTW3_INCLUDE_DIR OR NOT FFTW3_LIBRARY)
  message(FATAL_ERROR "FFTW3 not found")
endif()

# edit makefile for sparseimaging if necessary
set(SPARSEIMAGING_DIR sparseimaging)
set(SPARSEIMAGING_BUILD_DIR ${PROJECT_SOURCE_DIR}/${SPARSEIMAGING_DIR}/c++)
set(SPARSEIMAGING_MAKEFILE makefile.priism)
message(STATUS "FFTW3_INCLUDE_DIR is ${FFTW3_INCLUDE_DIR}")
execute_process(COMMAND echo ${FFTW3_INCLUDE_DIR}
                COMMAND sed -e "s/include/lib64/g"
                COMMAND tr -d "\n"
                OUTPUT_VARIABLE FFTW3_LIBRARY_DIR)
if(NOT EXISTS ${FFTW3_LIBRARY_DIR}/libfftw3.so)
  execute_process(COMMAND echo ${FFTW3_INCLUDE_DIR}
                COMMAND sed -e "s/include/lib/g"
                COMMAND tr -d "\n"
                OUTPUT_VARIABLE FFTW3_LIBRARY_DIR)
endif()
message(STATUS "FFTW3_LIBRARY_DIR is ${FFTW3_LIBRARY_DIR}")
if(USE_INTEL_COMPILER)
  execute_process(COMMAND sed -e "s:^CFLAGS=.*$:CFLAGS=-O3 -ipo -qopenmp -xHost -I${FFTW3_INCLUDE_DIR}:g" makefile
                  COMMAND sed -e "s:-O2 -Wall:-Wall:g"
                  COMMAND sed -e "s:^CXX=.*:CXX=icpc:g"
                  OUTPUT_FILE ${SPARSEIMAGING_MAKEFILE}
                  WORKING_DIRECTORY ${SPARSEIMAGING_BUILD_DIR})
else()
  execute_process(COMMAND sed -e "s:CFLAGS=-O2:CFLAGS=-O2 -I${FFTW3_INCLUDE_DIR}:g" makefile
                  COMMAND sed -e "s:-lrt:-lstdc++:g"
                  COMMAND sed -e "s:^CLIBS_FFTW = :CLIBS_FFTW = -L${FFTW3_LIBRARY_DIR} :g"
                  COMMAND sed -e "s:-O2:-O3:g"
                  COMMAND sed -e "s:CXX=.*$:CXX=${CMAKE_CXX_COMPILER}:g"
                  COMMAND sed -e "s:c++[0-9][0-9]:c++11:g"
                  OUTPUT_FILE ${SPARSEIMAGING_MAKEFILE}
                  WORKING_DIRECTORY ${SPARSEIMAGING_BUILD_DIR})
endif()
if(APPLE)
  # search path to Cellar directory for Apple Silicon model
  execute_process(COMMAND find /opt/homebrew/Cellar/libomp -name omp.h
                  COMMAND head -n 1
                  COMMAND xargs dirname
                  COMMAND tr -d "\n"
                  ERROR_QUIET
                  OUTPUT_VARIABLE OMP_INCLUDE_DIR)
  message(STATUS "OpenMP include directory (Silicon): ${OMP_INCLUDE_DIR}")
  execute_process(COMMAND find /opt/homebrew/Cellar/libomp -name libomp.dylib
                  COMMAND head -n 1
                  COMMAND xargs dirname
                  COMMAND tr -d "\n"
                  ERROR_QUIET
                  OUTPUT_VARIABLE OMP_LIBRARY_DIR)
  message(STATUS "OpenMP library directory (Silicon): ${OMP_LIBRARY_DIR}")
  if(OMP_INCLUDE_DIR STREQUAL "")
    # if it failed, try Cellar directory for Intel model
    execute_process(COMMAND find /usr/local/Cellar/libomp -name omp.h
                    COMMAND head -n 1
                    COMMAND xargs dirname
                    COMMAND tr -d "\n"
                    ERROR_QUIET
                    OUTPUT_VARIABLE OMP_INCLUDE_DIR)
    message(STATUS "OpenMP include file (Intel): ${OMP_INCLUDE_DIR}")
    execute_process(COMMAND find /usr/local/Cellar/libomp -name libomp.dylib
                    COMMAND head -n 1
                    COMMAND xargs dirname
                    COMMAND tr -d "\n"
                    ERROR_QUIET
                    OUTPUT_VARIABLE OMP_LIBRARY_DIR)
    message(STATUS "OpenMP library directory (Silicon): ${OMP_LIBRARY_DIR}")
  endif()

  if(NOT OMP_INCLUDE_DIR STREQUAL "")
    # add custom path
    execute_process(COMMAND sed -i -e "s:-fopenmp:-Xpreprocessor -fopenmp -I${OMP_INCLUDE_DIR} -L${OMP_LIBRARY_DIR} -lomp :g" ${SPARSEIMAGING_MAKEFILE}
                    WORKING_DIRECTORY ${SPARSEIMAGING_BUILD_DIR})
  else()
    execute_process(COMMAND sed -i -e "s:-fopenmp:-Xpreprocessor -fopenmp -lomp :g" ${SPARSEIMAGING_MAKEFILE}
                    WORKING_DIRECTORY ${SPARSEIMAGING_BUILD_DIR})
  endif()
endif()
if(EIGEN3_INCLUDE_DIR)
  message(STATUS "Edit makefile for sparseimaging")
  execute_process(COMMAND sed -i -e "s@/usr/include/eigen3@${EIGEN3_INCLUDE_DIR}@g" ${SPARSEIMAGING_MAKEFILE}
                  WORKING_DIRECTORY ${SPARSEIMAGING_BUILD_DIR})
endif()

# configure compile of sparseimaging to generate libmfista_fft.so
add_custom_target(sparseimaging make clean
                  COMMAND make -f ${SPARSEIMAGING_MAKEFILE} libraries
                  WORKING_DIRECTORY ${SPARSEIMAGING_BUILD_DIR})

# add priism module
add_custom_target(priism ALL echo ""
                  DEPENDS sparseimaging)

# install libmfista
install(PROGRAMS ${SPARSEIMAGING_BUILD_DIR}/libmfista_fft.so
        COMPONENT Smili
        DESTINATION priism/core)
install(PROGRAMS ${SPARSEIMAGING_BUILD_DIR}/libmfista_nufft.so
        COMPONENT Smili
        DESTINATION priism/core)

# clean_all
# clean_all will execute "make clean" as well as removing all downloaded files
add_custom_target(clean_all make clean
                  COMMAND rm -rf ${PROJECT_SOURCE_DIR}/${SAKURA_DIR}
                  COMMAND rm -rf ${PROJECT_SOURCE_DIR}/${SPARSEIMAGING_DIR}
                  COMMAND rm -rf ${PROJECT_SOURCE_DIR}/${SPARSEIMAGING_EXTRACT}
                  COMMAND rm -f  ${PROJECT_SOURCE_DIR}/${SAKURA_TAR}
                  COMMAND rm -f  ${CMAKE_BINARY_DIR}/${SAKURA_TAR}
                  COMMAND rm -f  ${CMAKE_BINARY_DIR}/${SPARSEIMAGING_ZIP}
                  COMMAND rm -f  ${CMAKE_BINARY_DIR}/${GTEST_ZIP}
                  COMMAND echo "All downloaded/extracted materials have been removed. You have to re-do cmake to get them.")
