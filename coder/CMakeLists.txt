cmake_minimum_required(VERSION 3.16)

project(echo_coder LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_library(ZSTD_LIBRARY zstd REQUIRED)
find_path(ZSTD_INCLUDE_DIR zstd.h REQUIRED)

add_library(echo_coder SHARED src/echo_coder.cpp)
target_include_directories(
    echo_coder
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
    PRIVATE ${ZSTD_INCLUDE_DIR}
)
target_link_libraries(echo_coder PRIVATE ${ZSTD_LIBRARY})
target_compile_options(echo_coder PRIVATE -O3 -Wall -Wextra -Wpedantic)
set_target_properties(echo_coder PROPERTIES OUTPUT_NAME echo_coder)

install(TARGETS echo_coder LIBRARY DESTINATION lib)
