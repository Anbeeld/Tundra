# Operate on the staged copies only. Resolve CUDA via the system runtime.
file(GLOB programs LIST_DIRECTORIES false "strata" "strata-*" "tp_probe" "nc_tp_probe")
foreach(program IN LISTS programs)
  file(RPATH_REMOVE FILE "${program}")
endforeach()
