cmake_minimum_required(VERSION 3.10)
project(fast_livo)

set(CMAKE_BUILD_TYPE "Release")
message(STATUS "Build Type: ${CMAKE_BUILD_TYPE}")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Set common compile options
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pthread -fexceptions")

# Specific settings for Debug build
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -O0 -g")

# Detect CPU architecture
message(STATUS "Current CPU architecture: ${CMAKE_SYSTEM_PROCESSOR}")

# Specific settings for Release build
# System PCL's explicitly instantiated cloud/filter code uses the distro's
# Eigen allocation configuration. On x86 with AVX, -march=native changes this
# translation unit to 32-byte handmade aligned allocation while system PCL may
# return ordinary 16-byte-malloc storage, causing invalid aligned_free() during
# cloud replacement/destruction. Keep the default ABI-compatible with PCL.
option(FL2_ENABLE_NATIVE_ARCH "Enable CPU-specific tuning; only with matching PCL/Eigen allocation ABI" OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm|aarch64|ARM|AARCH64)")
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    # 64-bit ARM optimizations (e.g., RK3588 and Jetson Orin NX)
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -mcpu=native -mtune=native -ffast-math")
    message(STATUS "Using 64-bit ARM optimizations: -O3 -mcpu=native -mtune=native -ffast-math")
  else()
    # 32-bit ARM optimizations with NEON support
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -mcpu=native -mtune=native -mfpu=neon -ffast-math")
    message(STATUS "Using 32-bit ARM optimizations: -O3 -mcpu=native -mtune=native -mfpu=neon -ffast-math")
  endif()
  add_definitions(-DARM_ARCH)
else()
  # x86-64 (Intel/AMD) optimizations
  if(FL2_ENABLE_NATIVE_ARCH)
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -march=native -mtune=native -funroll-loops") #-flto
    message(STATUS "Using general x86 optimizations: -O3 -march=native -mtune=native -funroll-loops")
  else()
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -funroll-loops")
    message(STATUS "Using portable x86 optimizations: -O3 -funroll-loops (native arch disabled)")
  endif()
  add_definitions(-DX86_ARCH)
endif()

# Define project root directory
add_definitions(-DROOT_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/\")

# Detect CPU core count for potential multithreading optimization
include(ProcessorCount)
ProcessorCount(N)
message(STATUS "Processor count: ${N}")

# Set the number of cores for multithreading. FL2_PARITY_MP_PROC_NUM is an
# explicit diagnostic override; 1 disables MP_EN so sequence-level parity can
# separate reduction-order nondeterminism from context mismatch. Default 0
# preserves the original auto-detected behavior for all non-parity builds.
set(FL2_PARITY_MP_PROC_NUM "0" CACHE STRING
    "Parity diagnostic: force MP_PROC_NUM (1 disables MP_EN); 0 = auto")
option(FL2_PARITY_GUARD_VIO_IMAGE_FOOTPRINT
       "Skip only current-frame VIO residuals whose actual interpolated/gradient taps leave the image"
       OFF)
if(FL2_PARITY_GUARD_VIO_IMAGE_FOOTPRINT)
  add_definitions(-DFL2_PARITY_GUARD_VIO_IMAGE_FOOTPRINT)
endif()
if(NOT FL2_PARITY_MP_PROC_NUM STREQUAL "0")
  set(PROC_NUM "${FL2_PARITY_MP_PROC_NUM}")
  if(PROC_NUM GREATER 1)
    add_definitions(-DMP_EN -DMP_PROC_NUM=${PROC_NUM})
  else()
    add_definitions(-DMP_PROC_NUM=1)
  endif()
  message(STATUS "Parity MP override: Cores: ${PROC_NUM}")
elseif(N GREATER 4)
  math(EXPR PROC_NUM "4")
  add_definitions(-DMP_EN -DMP_PROC_NUM=${PROC_NUM})
  message(STATUS "Multithreading enabled. Cores: ${PROC_NUM}")
elseif(N GREATER 1)
  math(EXPR PROC_NUM "${N}")
  add_definitions(-DMP_EN -DMP_PROC_NUM=${PROC_NUM})
  message(STATUS "Multithreading enabled. Cores: ${PROC_NUM}")
else()
  add_definitions(-DMP_PROC_NUM=1)
  message(STATUS "Single core detected. Multithreading disabled.")
endif()

# Check for OpenMP support
find_package(OpenSSL REQUIRED)
find_package(OpenMP QUIET)
if(OpenMP_CXX_FOUND)
  message(STATUS "OpenMP found")
  add_compile_options(${OpenMP_CXX_FLAGS})
else()
  message(STATUS "OpenMP not found, proceeding without it")
endif()

# Check for mimalloc support
find_package(mimalloc QUIET)
if(mimalloc_FOUND)
  message(STATUS "mimalloc found")
else()
  message(STATUS "mimalloc not found, proceeding without it")
endif()

# Find ament and required dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclpy REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(pcl_ros REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(rosbag2_cpp QUIET)
# Support both livox_ros_driver2 (newer) and livox_interfaces (older) CustomMsg
find_package(livox_ros_driver2 QUIET)
find_package(livox_interfaces QUIET
  PATHS "${CMAKE_SOURCE_DIR}/../../install/livox_interfaces/share/livox_interfaces/cmake"
)
if(livox_ros_driver2_FOUND)
  message(STATUS "Found livox_ros_driver2")
  add_definitions(-DUSE_LIVOX_ROS_DRIVER2)
endif()
if(livox_interfaces_FOUND)
  message(STATUS "Found livox_interfaces")
  add_definitions(-DUSE_LIVOX_INTERFACES)
endif()
if(NOT livox_ros_driver2_FOUND AND NOT livox_interfaces_FOUND)
  message(FATAL_ERROR "Neither livox_ros_driver2 nor livox_interfaces found!")
endif()
find_package(vikit_common REQUIRED)
find_package(vikit_ros REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(image_transport REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(PCL REQUIRED)
find_package(OpenCV REQUIRED)
find_package(Sophus REQUIRED)
# SophusConfig.cmake 只导出 imported target Sophus::Sophus，不设 Sophus_INCLUDE_DIRS，
# 这里显式取一次，否则 flags.make 里没有 sophus/ 头路径（sophus/se3.hpp 找不到）。
# SophusConfig.cmake 只导出 imported target Sophus::Sophus，不设 Sophus_INCLUDE_DIRS，
# 导致 flags.make 里没有 sophus/ 头路径（sophus/se3.hpp 找不到）。这里显式兜底。
get_target_property(Sophus_INCLUDE_DIRS Sophus::Sophus INTERFACE_INCLUDE_DIRECTORIES)
if(NOT Sophus_INCLUDE_DIRS)
  # Sophus_DIR 形如 <prefix>/share/sophus/cmake
  get_filename_component(_sophus_prefix "${Sophus_DIR}/../../.." ABSOLUTE)
  set(Sophus_INCLUDE_DIRS "${_sophus_prefix}/include")
  message(WARNING "Sophus_INCLUDE_DIRS 回退为 ${Sophus_INCLUDE_DIRS}")
endif()
if(NOT EXISTS "${Sophus_INCLUDE_DIRS}/sophus/se3.hpp" AND EXISTS "/opt/ros/humble/include/sophus/se3.hpp")
  list(APPEND Sophus_INCLUDE_DIRS "/opt/ros/humble/include")
endif()

find_package(Boost REQUIRED COMPONENTS thread)
find_package(fmt REQUIRED)

# Include directories for dependencies
include_directories(
  ${EIGEN3_INCLUDE_DIR}
  ${PCL_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${Sophus_INCLUDE_DIRS}
  ${vikit_common_INCLUDE_DIRS}
  ${vikit_ros_INCLUDE_DIRS}
  include
)

set(dependencies
  rclcpp
  rclpy
  geometry_msgs
  nav_msgs
  sensor_msgs
  visualization_msgs
  cv_bridge
  vikit_common
  vikit_ros
  image_transport
  pcl_ros
  pcl_conversions
  tf2_ros
)
if(livox_ros_driver2_FOUND)
  list(APPEND dependencies livox_ros_driver2)
endif()
if(livox_interfaces_FOUND)
  list(APPEND dependencies livox_interfaces)
endif()
if(rosbag2_cpp_FOUND)
  list(APPEND dependencies rosbag2_cpp)
endif()

set(COMMON_DEPENDENCIES OpenMP::OpenMP_CXX fmt::fmt)

# link_directories(${COMMON_DEPENDENCIES}
#   ${vikit_common_LIBRARIES}/libvikit_common.so
#   ${vikit_ros_LIBRARIES}/libvikit_ros.so
# )

# Add libraries
add_library(vio src/vio.cpp src/frame.cpp src/visual_point.cpp)
add_library(lio src/voxel_map.cpp)
add_library(pre src/preprocess.cpp)
add_library(imu_proc src/IMU_Processing.cpp)
add_library(laser_mapping src/LIVMapper.cpp)
add_library(utils src/utils.cpp)
if(rosbag2_cpp_FOUND)
  target_compile_definitions(laser_mapping PUBLIC FAST_LIVO_HAS_ROSBAG2_CPP=1)
endif()

ament_target_dependencies(vio ${dependencies} )
ament_target_dependencies(lio ${dependencies})
ament_target_dependencies(pre ${dependencies})
ament_target_dependencies(imu_proc ${dependencies})
ament_target_dependencies(laser_mapping ${dependencies})

# linking libraries or executables to public dependencies
find_library(VIKIT_COMMON_LIB vikit_common
    HINTS ${CMAKE_INSTALL_PREFIX}/../vikit_common/lib
          ${vikit_common_LIBRARY_DIRS} ${vikit_common_LIB_DIRS}
          $ENV{HOME}/fastlivo2_ws/install/vikit_common/lib
          $ENV{HOME}/fastlivo2_ws/build/vikit_common)
find_library(VIKIT_ROS_LIB vikit_ros
    HINTS ${CMAKE_INSTALL_PREFIX}/../vikit_ros/lib
          ${vikit_ros_LIBRARY_DIRS} ${vikit_ros_LIB_DIRS})
if(NOT VIKIT_COMMON_LIB AND vikit_common_LIBRARIES)
  list(FILTER vikit_common_LIBRARIES INCLUDE REGEX "vikit_common")
  list(GET vikit_common_LIBRARIES 0 VIKIT_COMMON_LIB)
endif()
if(NOT VIKIT_ROS_LIB AND vikit_ros_LIBRARIES)
  list(FILTER vikit_ros_LIBRARIES INCLUDE REGEX "vikit_ros")
  list(GET vikit_ros_LIBRARIES 0 VIKIT_ROS_LIB)
endif()
if(NOT VIKIT_COMMON_LIB)
  message(FATAL_ERROR "vikit_common library not found; source its install/setup.bash or set VIKIT_COMMON_LIB")
endif()
target_link_libraries(laser_mapping
    ${VIKIT_COMMON_LIB}
    ${VIKIT_ROS_LIB}
    ${COMMON_DEPENDENCIES}
    OpenSSL::Crypto
)
target_link_libraries(vio ${COMMON_DEPENDENCIES})
target_link_libraries(lio utils ${COMMON_DEPENDENCIES})
target_link_libraries(pre ${COMMON_DEPENDENCIES})
target_link_libraries(imu_proc ${COMMON_DEPENDENCIES})

# Add the main executable
add_executable(fastlivo_mapping src/main.cpp)

ament_target_dependencies(fastlivo_mapping ${dependencies})

# Link libraries to the executable
target_link_libraries(fastlivo_mapping
  laser_mapping
  vio
  lio
  pre
  imu_proc
  ${PCL_LIBRARIES}
  ${OpenCV_LIBRARIES}
  ${Sophus_LIBRARIES}
  ${Boost_LIBRARIES}
)

# Link mimalloc if found
if(mimalloc_FOUND)
  target_link_libraries(fastlivo_mapping mimalloc)
endif()

# Install the executable and algorithm libraries for the split/adapter package.
install(TARGETS
  fastlivo_mapping
  DESTINATION lib/${PROJECT_NAME}
)
install(TARGETS
  vio lio pre imu_proc laser_mapping utils
  EXPORT export_fast_livo
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
  INCLUDES DESTINATION include
)
install(DIRECTORY include/ DESTINATION include)
ament_export_targets(export_fast_livo HAS_LIBRARY_TARGET)

install(
  DIRECTORY config launch rviz_cfg
  DESTINATION share/${PROJECT_NAME}
)

# Export dependencies
ament_export_dependencies(
  rclcpp
  rclpy
  vikit_common
  vikit_ros
  cv_bridge
  image_transport
  OpenMP
  fmt
  Sophus
  geometry_msgs
  nav_msgs
  sensor_msgs
  pcl_ros
  pcl_conversions
  tf2_ros
  rosbag2_cpp
  Eigen3
  PCL
  OpenCV 
  Sophus
)

ament_package()