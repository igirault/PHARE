
if (test AND ${PHARE_EXEC_LEVEL_MIN} GREATER 0) # 0 = no tests

  if(withPCH)
    phare_add_pch_target(phare_pch_test_core
      HEADERS ${PHARE_PCH_TEST_CORE_HEADERS} LIBS phare_core ${GTEST_LIBS} OPTIONS -fPIE)
    phare_add_pch_target(phare_pch_test_amr
      HEADERS ${PHARE_PCH_TEST_AMR_HEADERS} LIBS phare_simulator ${GTEST_LIBS} OPTIONS -fPIE)
    foreach(t phare_pch_test_core phare_pch_test_amr)
      set_target_properties(${t} PROPERTIES POSITION_INDEPENDENT_CODE OFF)
      target_include_directories(${t} PRIVATE ${GTEST_INCLUDE_DIRS})
    endforeach()
  endif()

  # each directory adds its own subdirectories
  add_subdirectory(tests)
  add_subdirectory(pyphare/pyphare_tests)
endif()
