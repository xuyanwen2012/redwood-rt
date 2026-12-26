find_package(Threads REQUIRED)

function(redwood_add_example name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE redwood::backend Threads::Threads)
endfunction()

# The nine Grove workloads: three programs with three metrics each.
redwood_add_example(nn knn/Main.cpp)
target_compile_definitions(nn PRIVATE REDWOOD_K=1)

redwood_add_example(knn knn/Main.cpp)
target_compile_definitions(knn PRIVATE REDWOOD_K=32)

redwood_add_example(barnes barnes/Main.cpp)
