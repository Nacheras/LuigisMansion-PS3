// C++98 replacement for the Pikmin port's rsx_alloc.h (Luigi's Mansion builds with Cell SDK GCC 4.1.1: no
// alias templates, no variadics). Containers use the default allocator: Luigi's does not replace operator new.
#ifndef LM_RSX_ALLOC_H
#define LM_RSX_ALLOC_H
#include <list>
#include <stack>
#include <deque>
#include <vector>
#include <string>
#include <new>
#include <stddef.h>
#include <stdlib.h>
namespace gfx {
template <class T> struct Vec : public std::vector<T> {
    Vec() {}
    template <class I> Vec(I a, I b) : std::vector<T>(a, b) {}
};
template <class T> struct List : public std::list<T> {};
template <class T> struct Stack : public std::stack<T, std::deque<T> > {};
typedef std::string Str;
template <class T> T* create() { return new T(); }
template <class T> void destroy(T* p) { delete p; }
}
#endif
