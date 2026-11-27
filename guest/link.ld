ENTRY(_start)

SECTIONS
{
  . = 0x00000000;
  .text : {
    KEEP(*(.text.start))
    *(.text .text.*)
  }
  . = ALIGN(4);
  .rodata : {
    *(.rodata .rodata.*)
    *(.srodata .srodata.*)
  }
  . = ALIGN(4);
  .data : {
    *(.data .data.*)
    *(.sdata .sdata.*)
  }
  . = ALIGN(4);
  .bss : {
    *(.bss .bss.*)
    *(.sbss .sbss.*)
    *(COMMON)
  }
  __global_pointer$ = 0x00000800;
}
