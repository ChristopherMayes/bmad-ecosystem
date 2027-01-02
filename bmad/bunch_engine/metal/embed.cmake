# Writes the shader source as a C array: cmake -DSHADER=... -DHEADER=... -DOUT=... -P embed.cmake
# The include of the device kernels is replaced by the file, since the Metal compiler gets a string and no directory.

FILE (READ "${SHADER}" shader)
FILE (READ "${HEADER}" header)
SET (line "#include \"../bunch_engine_dev_kern.h\"\n")
STRING (FIND "${shader}" "${line}" at)
IF (at EQUAL -1)
  MESSAGE (FATAL_ERROR "${SHADER} does not include the device kernels")
ENDIF ()
STRING (REPLACE "${line}" "${header}" source "${shader}")
FILE (WRITE "${OUT}.txt" "${source}")
FILE (READ "${OUT}.txt" hex HEX)
STRING (REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," hex "${hex}")
FILE (WRITE "${OUT}" "static const unsigned char shader_source[] = {${hex}0};\n")
