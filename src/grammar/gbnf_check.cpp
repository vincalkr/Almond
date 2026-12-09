// gbnf_check GRAMMAR_FILE: reads JSON lines (one string each: the text to test) from stdin and prints, per line,
// "ok" when the grammar accepts the whole text and is complete there, "partial" when it accepts it as a prefix,
// "no" otherwise.  The server's grammar tests use it (serve/test_grammar.py) when it is built.
#include "gbnf.h"

#include <fstream>
#include <iostream>
#include <sstream>

static std::string unjson(const std::string& s) {   // a JSON string literal: the escapes the tests use
    std::string o;
    for (size_t i = 1; i + 1 < s.size(); ++i) {
        if (s[i] != '\\') { o += s[i]; continue; }
        char c = s[++i];
        if (c == 'n') o += '\n'; else if (c == 't') o += '\t'; else if (c == 'r') o += '\r';
        else if (c == 'u') { unsigned v = std::stoul(s.substr(i + 1, 4), nullptr, 16); i += 4;
            if (v < 0x80) o += (char) v; else if (v < 0x800) { o += (char) (0xC0 | v >> 6); o += (char) (0x80 | (v & 63)); }
            else { o += (char) (0xE0 | v >> 12); o += (char) (0x80 | ((v >> 6) & 63)); o += (char) (0x80 | (v & 63)); } }
        else o += c;
    }
    return o;
}

int main(int argc, char** argv) {
    if (argc != 2) { std::cerr << "usage: gbnf_check GRAMMAR_FILE < lines\n"; return 2; }
    std::ifstream f(argv[1]);
    std::stringstream ss;
    ss << f.rdbuf();
    llama_grammar* g0 = llama_grammar_init_impl(ss.str().c_str(), "root");
    if (!g0) { std::cout << "parse-error\n"; return 1; }
    std::string line;
    while (std::getline(std::cin, line)) {
        llama_grammar g = *g0;
        const bool ok = llama_grammar_accept_piece(g, unjson(line));
        bool done = false;
        for (auto& st : g.stacks) done = done || st.empty();
        std::cout << (!ok ? "no" : done ? "ok" : "partial") << "\n";
    }
    return 0;
}
