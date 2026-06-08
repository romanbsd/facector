if(NOT DEFINED url OR NOT DEFINED output)
    message(FATAL_ERROR "download_file.cmake requires -Durl=... and -Doutput=...")
endif()

get_filename_component(output_dir "${output}" DIRECTORY)
file(MAKE_DIRECTORY "${output_dir}")

if(EXISTS "${output}")
    message(STATUS "Using existing file: ${output}")
    return()
endif()

file(DOWNLOAD
    "${url}"
    "${output}"
    SHOW_PROGRESS
    STATUS download_status
    TLS_VERIFY ON)

list(GET download_status 0 status_code)
list(GET download_status 1 status_message)
if(NOT status_code EQUAL 0)
    file(REMOVE "${output}")
    message(FATAL_ERROR "Failed to download ${url}: ${status_message}")
endif()
