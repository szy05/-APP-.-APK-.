cmake_minimum_required(VERSION 3.22.1)
project(mobile_training)

add_library(mobile_training SHARED native_benchmark.cpp)
find_library(log-lib log)
target_link_libraries(mobile_training ${log-lib})
target_compile_options(mobile_training PRIVATE -O3 -ffp-contract=fast)
