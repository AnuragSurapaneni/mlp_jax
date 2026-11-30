cmake_minimum_required(VERSION 3.20)
project(mlp_jax_vtk_inference LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(VTK 9 REQUIRED COMPONENTS CommonCore CommonDataModel IOXML IOXMLParser)
find_package(nlohmann_json 3.10 REQUIRED)
set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime C/C++ installation prefix")
find_path(ONNXRUNTIME_INCLUDE onnxruntime_cxx_api.h
  HINTS "${ONNXRUNTIME_ROOT}" PATH_SUFFIXES include include/onnxruntime
  include/onnxruntime/core/session REQUIRED)
find_library(ONNXRUNTIME_LIBRARY onnxruntime
  HINTS "${ONNXRUNTIME_ROOT}" PATH_SUFFIXES lib REQUIRED)
add_executable(vtk_infer main.cpp)
target_include_directories(vtk_infer PRIVATE "${ONNXRUNTIME_INCLUDE}")
target_link_libraries(vtk_infer PRIVATE ${VTK_LIBRARIES} nlohmann_json::nlohmann_json
  "${ONNXRUNTIME_LIBRARY}")
vtk_module_autoinit(TARGETS vtk_infer MODULES ${VTK_LIBRARIES})
