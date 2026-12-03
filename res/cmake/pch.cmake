# Precompiled headers for third-party code only (-DwithPCH=ON).
# Never list PHARE headers here: editing one would rebuild every unit.
# One PCH per kind of target is shared through REUSE_FROM by every unit of
# every cpp_<id> module.

set(PHARE_PCH_STD
  <algorithm> <array> <atomic> <bit> <cassert> <cmath> <concepts> <csignal> <cstddef>
  <cstdint> <cstdlib> <cstring> <ctime> <exception> <filesystem> <format> <fstream>
  <functional> <initializer_list> <iomanip> <iostream> <iterator> <limits> <list> <map>
  <memory> <numbers> <numeric> <optional> <ostream> <random> <ranges> <set> <span>
  <sstream> <stdexcept> <string> <string_view> <tuple> <typeinfo> <type_traits>
  <unordered_map> <utility> <variant> <vector>
)

set(PHARE_PCH_SAMRAI
  <mpi.h>
  <SAMRAI/algs/TimeRefinementIntegrator.h> <SAMRAI/algs/TimeRefinementLevelStrategy.h>
  <SAMRAI/geom/CartesianGridGeometry.h> <SAMRAI/geom/CartesianPatchGeometry.h>
  <SAMRAI/hier/BoundaryBox.h> <SAMRAI/hier/Box.h> <SAMRAI/hier/BoxContainer.h>
  <SAMRAI/hier/BoxGeometry.h> <SAMRAI/hier/BoxOverlap.h> <SAMRAI/hier/CoarseFineBoundary.h>
  <SAMRAI/hier/CoarsenOperator.h> <SAMRAI/hier/Connector.h> <SAMRAI/hier/GlobalId.h>
  <SAMRAI/hier/HierarchyNeighbors.h> <SAMRAI/hier/IntVector.h> <SAMRAI/hier/Patch.h>
  <SAMRAI/hier/PatchData.h> <SAMRAI/hier/PatchDataFactory.h>
  <SAMRAI/hier/PatchDataRestartManager.h> <SAMRAI/hier/PatchDescriptor.h>
  <SAMRAI/hier/PatchGeometry.h> <SAMRAI/hier/PatchHierarchy.h> <SAMRAI/hier/PatchLevel.h>
  <SAMRAI/hier/RefineOperator.h> <SAMRAI/hier/TimeInterpolateOperator.h>
  <SAMRAI/hier/Transformation.h> <SAMRAI/hier/Variable.h> <SAMRAI/hier/VariableDatabase.h>
  <SAMRAI/mesh/BalanceUtilities.h> <SAMRAI/mesh/BergerRigoutsos.h>
  <SAMRAI/mesh/CascadePartitioner.h> <SAMRAI/mesh/GriddingAlgorithm.h>
  <SAMRAI/mesh/StandardTagAndInitStrategy.h> <SAMRAI/mesh/StandardTagAndInitialize.h>
  <SAMRAI/mesh/TileClustering.h> <SAMRAI/mesh/TreeLoadBalancer.h>
  <SAMRAI/pdat/CellData.h> <SAMRAI/pdat/CellDataFactory.h> <SAMRAI/pdat/CellGeometry.h>
  <SAMRAI/pdat/CellOverlap.h> <SAMRAI/pdat/CellVariable.h>
  <SAMRAI/tbox/Database.h> <SAMRAI/tbox/DatabaseBox.h> <SAMRAI/tbox/Dimension.h>
  <SAMRAI/tbox/InputManager.h> <SAMRAI/tbox/MemoryDatabase.h> <SAMRAI/tbox/MemoryUtilities.h>
  <SAMRAI/tbox/RestartManager.h> <SAMRAI/tbox/SAMRAIManager.h> <SAMRAI/tbox/SAMRAI_MPI.h>
  <SAMRAI/xfer/BoxGeometryVariableFillPattern.h> <SAMRAI/xfer/CoarsenAlgorithm.h>
  <SAMRAI/xfer/CoarsenSchedule.h> <SAMRAI/xfer/PatchLevelBorderFillPattern.h>
  <SAMRAI/xfer/PatchLevelInteriorFillPattern.h> <SAMRAI/xfer/RefineAlgorithm.h>
  <SAMRAI/xfer/RefineClasses.h> <SAMRAI/xfer/RefinePatchStrategy.h>
  <SAMRAI/xfer/RefineSchedule.h> <SAMRAI/xfer/RefineTransactionFactory.h>
  <SAMRAI/xfer/VariableFillPattern.h>
)

set(PHARE_PCH_HIGHFIVE)
if(HighFive)
  set(PHARE_PCH_HIGHFIVE <highfive/H5File.hpp> <highfive/H5Easy.hpp> <highfive/H5Version.hpp>)
endif()

set(PHARE_PCH_PYBIND
  <pybind11/pybind11.h> <pybind11/stl.h> <pybind11/numpy.h> <pybind11/functional.h>
  <pybind11/complex.h> <pybind11/chrono.h>
)

set(PHARE_PCH_GTEST <gtest/gtest.h> <gmock/gmock.h>)

# Python.h must come before any standard header
set(PHARE_PCH_MODULE_HEADERS
  ${PHARE_PCH_PYBIND} ${PHARE_PCH_STD} ${PHARE_PCH_SAMRAI} ${PHARE_PCH_HIGHFIVE})
set(PHARE_PCH_TEST_CORE_HEADERS ${PHARE_PCH_STD} ${PHARE_PCH_GTEST})
set(PHARE_PCH_TEST_AMR_HEADERS
  ${PHARE_PCH_STD} ${PHARE_PCH_SAMRAI} ${PHARE_PCH_HIGHFIVE} ${PHARE_PCH_GTEST})

# A network file system can report another mtime for a header that did not
# change: clang then rejects the PCH unless it may compare the content.
set(PHARE_PCH_OPTIONS)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|IntelLLVM")
  set(PHARE_PCH_OPTIONS -fpch-validate-input-files-content)
endif()

function(phare_reuse_pch target from)
  if(withPCH AND TARGET ${from})
    target_compile_options(${target} PRIVATE ${PHARE_PCH_OPTIONS})
    target_precompile_headers(${target} REUSE_FROM ${from})
  endif()
endfunction(phare_reuse_pch)

# GCC rejects a PCH built with a macro the using unit does not define, so a
# test reuses the PCH whose usage requirements (MPI, HDF5 macros) it shares.
function(phare_links_to target lib out)
  set(queue ${target})
  set(seen)
  set(found FALSE)
  while(queue)
    list(POP_FRONT queue t)
    if(t STREQUAL lib)
      set(found TRUE)
      break()
    endif()
    if(NOT TARGET ${t} OR t IN_LIST seen)
      continue()
    endif()
    list(APPEND seen ${t})
    get_target_property(type ${t} TYPE)
    set(props INTERFACE_LINK_LIBRARIES)
    if(NOT type STREQUAL "INTERFACE_LIBRARY")
      list(APPEND props LINK_LIBRARIES)
    endif()
    foreach(prop IN LISTS props)
      get_target_property(libs ${t} ${prop})
      if(libs)
        list(APPEND queue ${libs})
      endif()
    endforeach()
  endwhile()
  set(${out} ${found} PARENT_SCOPE)
endfunction(phare_links_to)

function(phare_reuse_test_pch target)
  phare_links_to(${target} phare_amr amr)
  if(amr)
    phare_reuse_pch(${target} phare_pch_test_amr)
  else()
    phare_reuse_pch(${target} phare_pch_test_core)
  endif()
endfunction(phare_reuse_test_pch)

function(phare_defer_test_pch target)
  if(withPCH)
    cmake_language(EVAL CODE
      "cmake_language(DEFER DIRECTORY [[${PHARE_PROJECT_DIR}]] CALL phare_reuse_test_pch [[${target}]])")
  endif()
endfunction(phare_defer_test_pch)

function(phare_add_pch_target name)
  cmake_parse_arguments(ARG "" "" "HEADERS;LIBS;OPTIONS" ${ARGN})
  set(src ${CMAKE_BINARY_DIR}/${name}.cpp)
  if(NOT EXISTS ${src})
    file(WRITE ${src} "")
  endif()
  add_library(${name} OBJECT ${src})
  target_link_libraries(${name} PRIVATE ${ARG_LIBS})
  target_compile_options(${name} PRIVATE
    ${PHARE_WERROR_FLAGS} -DPHARE_HAS_HIGHFIVE=${PHARE_HAS_HIGHFIVE} ${ARG_OPTIONS}
    ${PHARE_PCH_OPTIONS})
  target_precompile_headers(${name} PRIVATE ${ARG_HEADERS})
endfunction(phare_add_pch_target)
