#pragma once
#include <stddef.h>
extern "C" {
void cc_bind(void *src,void *dst,size_t elements);
void cc_initialize();
void cc_prepare();
void cc_launch_window();
void cc_result(unsigned repeat,double ms);
}
