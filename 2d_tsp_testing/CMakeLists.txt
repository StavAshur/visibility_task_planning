# Standalone build of the 2D TSP testing harness.
#
# NOT part of the catkin package: this directory has no package.xml and the
# package CMakeLists.txt does not add_subdirectory() it, so catkin never sees
# it. It needs no ROS -- only a C++14 compiler -- and pulls the production
# E-GTSP heuristics from ../include/visual_based_planning/algorithms/GTSP.h.
#
#   mkdir -p build && cd build && cmake .. && make
#   ./tsp2d ../configs/example.txt
cmake_minimum_required(VERSION 3.5)
project(tsp2d CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_executable(tsp2d src/tsp2d.cpp)
target_include_directories(tsp2d PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/../include)
target_compile_options(tsp2d PRIVATE -Wall -Wextra)
