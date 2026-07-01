cmake_minimum_required(VERSION 3.18)
project(mvrtree_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Build libspatialindex as a minimal static library: no shared lib, no tests,
# no command-line tools. We only need the "spatialindex" target.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)

add_subdirectory(vendor/libspatialindex EXCLUDE_FROM_ALL)

find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_mvrtree src/bindings.cc)
target_link_libraries(_mvrtree PRIVATE spatialindex)
target_include_directories(_mvrtree PRIVATE vendor/libspatialindex/include)

install(TARGETS _mvrtree LIBRARY DESTINATION .)
