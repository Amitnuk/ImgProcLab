add_executable(ImgProcLabTest 
               ${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp
               ${CMAKE_CURRENT_SOURCE_DIR}/src/ImageDifference.cpp )


target_include_directories(ImgProcLabTest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries( ImgProcLabTest PRIVATE ImgProcLab )



enable_testing()
add_test(NAME App COMMAND ImgProcLabTest "${CMAKE_SOURCE_DIR}/resources/parrot.png" 1 2.5 0 )
