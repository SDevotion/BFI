cmake_minimum_required(VERSION 3.16)
project(vk_bfi_layer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(VKBFI_SYSTEM_HEADERS "Use system Vulkan headers instead of fetching" ON)

if(VKBFI_SYSTEM_HEADERS)
    find_path(VULKAN_INCLUDE_DIR vulkan/vk_layer.h
        PATHS /usr/include /usr/local/include
        REQUIRED)
else()
    include(FetchContent)
    FetchContent_Declare(VulkanHeaders
        GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
        GIT_TAG vulkan-sdk-1.3.296.0)
    FetchContent_MakeAvailable(VulkanHeaders)
    set(VULKAN_INCLUDE_DIR ${vulkanheaders_SOURCE_DIR}/include)
endif()

add_library(VkLayer_bfi SHARED src/bfi_layer.cpp)
target_include_directories(VkLayer_bfi PRIVATE ${VULKAN_INCLUDE_DIR})
target_compile_options(VkLayer_bfi PRIVATE -fvisibility=hidden -Wall -Wextra)
find_package(Threads REQUIRED)
target_link_libraries(VkLayer_bfi PRIVATE Threads::Threads)
set_target_properties(VkLayer_bfi PROPERTIES PREFIX "lib" OUTPUT_NAME "VkLayer_bfi")

# layer must NOT link libvulkan - all calls go through the loader dispatch chain
install(TARGETS VkLayer_bfi LIBRARY DESTINATION share/vulkan/implicit_layer.d)
install(FILES VkLayer_bfi.json DESTINATION share/vulkan/implicit_layer.d)
