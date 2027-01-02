cmake_minimum_required(VERSION 3.16)
project(DB VERSION 0.1.0 LANGUAGES CXX)

# Enforce C++17 (change to 20 or 23 if desired) and disable non-standard compiler extensions
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Export compile_commands.json (useful for IDEs, clangd, and static analysis)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Collect source files from src/
file(GLOB_RECURSE PROJECT_SOURCES CONFIGURE_DEPENDS "src/*.cpp")

list(REMOVE_ITEM COMMON_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/src/testmain.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/testrecall.cpp"
)
option(RECALL_TEST "Build using testrecall.cpp instead of testmain.cpp" OFF)

if(RECALL_TEST)
    set(MAIN_FILE src/testrecall.cpp)
else()
    set(MAIN_FILE src/testmain.cpp)
endif()
# Create the executable target
add_executable(DB ${COMMON_SOURCES} ${MAIN_FILE} src/HNSW.cpp)

# Include headers from include/ (if you have public/shared headers)
target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# Enable helpful compiler warnings
if(MSVC)
    target_compile_options(${PROJECT_NAME} PRIVATE /W4)
else()
    target_compile_options(${PROJECT_NAME} PRIVATE -Wall -Wextra -Wpedantic)
endif()
