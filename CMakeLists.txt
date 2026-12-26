cmake_minimum_required(VERSION 3.16)
project(my_project VERSION 0.1.0 LANGUAGES CXX)

# Enforce C++17 (change to 20 or 23 if desired) and disable non-standard compiler extensions
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Export compile_commands.json (useful for IDEs, clangd, and static analysis)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Collect source files from src/
file(GLOB_RECURSE PROJECT_SOURCES CONFIGURE_DEPENDS "src/*.cpp")

# Create the executable target
add_executable(${PROJECT_NAME} ${PROJECT_SOURCES})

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
