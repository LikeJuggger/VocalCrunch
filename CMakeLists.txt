cmake_minimum_required(VERSION 3.22)
project(VocalCrunch VERSION 0.1.0)
if (EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/../JUCE/CMakeLists.txt)
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../JUCE JUCE)
else()
  include(FetchContent)
  FetchContent_Declare(JUCE GIT_REPOSITORY https://github.com/juce-framework/JUCE.git GIT_TAG 7.0.12 GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(JUCE)
endif()
juce_add_plugin(VocalCrunch
    COMPANY_NAME "Jugger"
    PLUGIN_MANUFACTURER_CODE Jugr
    PLUGIN_CODE Vcrn
    FORMATS Standalone VST3
    PRODUCT_NAME "VocalCrunch"
    IS_SYNTH FALSE NEEDS_MIDI_INPUT FALSE
    COPY_PLUGIN_AFTER_BUILD FALSE)
target_sources(VocalCrunch PRIVATE Source/PluginProcessor.cpp Source/PluginEditor.cpp)
target_compile_definitions(VocalCrunch PUBLIC JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0 JUCE_DISPLAY_SPLASH_SCREEN=0)
target_link_libraries(VocalCrunch PRIVATE juce::juce_audio_utils juce::juce_audio_formats
    PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)
if (MINGW)
  target_link_options(VocalCrunch PRIVATE -static -static-libgcc -static-libstdc++)
endif()
if (MINGW)
  set_target_properties(VocalCrunch VocalCrunch_Standalone VocalCrunch_VST3 PROPERTIES CXX_EXTENSIONS ON)
  target_compile_options(VocalCrunch PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include cstring>" "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include cstdlib>")
endif()
