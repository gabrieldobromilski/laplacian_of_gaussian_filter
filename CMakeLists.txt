cmake_minimum_required(VERSION 3.28)
project(Fi1_Dobromilski_G)

set(CMAKE_CXX_STANDARD 23)
set(ENV{OPENCV_DIR} "C:\\OpenCV\\Build\\install")
set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "${CMAKE_SOURCE_DIR}/cmake/")
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

set(OpenCV_LIBS opencv_core opencv_imgproc opencv_highgui opencv_imgcodecs)


add_executable(Fi1_Dobromilski_G main.cpp)

target_link_libraries(Fi1_Dobromilski_G ${OpenCV_LIBS})