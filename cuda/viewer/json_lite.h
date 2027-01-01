#pragma once
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace igs::json {

struct Value {
    enum Kind { Null, Bool, Number, String, Array, Object } kind = Null;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<Value> arr;
    std::map<std::string, Value> obj;
    std::string name;

    const Value& of(Kind expected) const {
        constexpr const char* kinds[] = {"null", "a bool", "a number", "a string", "an array", "an object"};
        if (kind != expected)
            throw std::runtime_error(name + " must be " + kinds[expected] + ", got " + kinds[kind]);
        return *this;
    }
    const Value& at(const std::string& key) const {
        auto it = obj.find(key);
        if (it == obj.end()) throw std::runtime_error(name + ": missing key '" + key + "'");
        return it->second;
    }
    bool boolean() const { return of(Bool).b; }
    double number() const { return of(Number).num; }
    const std::string& string() const { return of(String).str; }
    const std::vector<Value>& array() const { return of(Array).arr; }
};

class Parser {
public:
    Parser(const std::string& text, const std::string& file) : s_(text), file_(file) {}
    Value parse() {
        Value v = value(file_);
        ws();
        if (i_ != s_.size()) fail("Extra data");
        return v;
    }

private:
    const std::string& s_;
    const std::string file_;
    size_t i_ = 0;

    [[noreturn]] void fail(const std::string& what) const {
        throw std::runtime_error(file_ + ": " + what + " (char " + std::to_string(i_) + ")");
    }
    void ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_;
    }
    bool lit(const std::string& w) {
        if (s_.compare(i_, w.size(), w) != 0) return false;
        i_ += w.size();
        return true;
    }
    bool take(char c) {
        ws();
        if (s_[i_] != c) return false;
        ++i_;
        return true;
    }
    template <class Item>
    void items(char close, const Item& item) {
        ++i_;
        if (take(close)) return;
        do item(); while (take(','));
        if (!take(close)) fail("Expecting ',' delimiter");
    }
    Value value(const std::string& name) {
        ws();
        Value v;
        v.name = name;
        const char c = s_[i_];
        if (c == '{') {
            v.kind = Value::Object;
            items('}', [&] {
                ws();
                if (s_[i_] != '"') fail("Expecting property name enclosed in double quotes");
                const std::string k = string_body();
                if (!take(':')) fail("Expecting ':' delimiter");
                v.obj[k] = value(file_ + ": " + k);
            });
            return v;
        }
        if (c == '[') {
            v.kind = Value::Array;
            items(']', [&] { v.arr.push_back(value(name)); });
            return v;
        }
        if (c == '"') { v.kind = Value::String; v.str = string_body(); return v; }
        if (lit("true")) { v.kind = Value::Bool; v.b = true; return v; }
        if (lit("false")) { v.kind = Value::Bool; v.b = false; return v; }
        if (lit("null")) return v;
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* begin = s_.c_str() + i_;
            char* end = nullptr;
            v.kind = Value::Number;
            v.num = std::strtod(begin, &end);
            if (end == begin) fail("Expecting value");
            i_ += (size_t)(end - begin);
            return v;
        }
        fail("Expecting value");
    }
    std::string string_body() {
        ++i_;
        std::string out;
        while (i_ < s_.size() && s_[i_] != '"') {
            char c = s_[i_++];
            if (c != '\\') { out += c; continue; }
            c = s_[i_++];
            switch (c) {
                case '"': case '\\': case '/': out += c; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    if (i_ + 4 > s_.size()) fail("Invalid \\uXXXX escape");
                    unsigned cp = (unsigned)std::stoul(s_.substr(i_, 4), nullptr, 16);
                    i_ += 4;
                    if (cp >= 0xD800 && cp < 0xDC00 && i_ + 6 <= s_.size() && s_[i_] == '\\' && s_[i_ + 1] == 'u') {
                        unsigned lo = (unsigned)std::stoul(s_.substr(i_ + 2, 4), nullptr, 16);
                        i_ += 6;
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    utf8(out, cp);
                    break;
                }
                default: --i_; fail("Invalid \\escape");
            }
        }
        if (i_ >= s_.size()) fail("Unterminated string");
        ++i_;
        return out;
    }
    static void utf8(std::string& out, unsigned cp) {
        if (cp < 0x80) out += (char)cp;
        else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) {
            out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F));
            out += (char)(0x80 | (cp & 0x3F));
        } else {
            out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 0x3F));
            out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F));
        }
    }
};

inline Value parse(const std::string& text, const std::string& file) { return Parser(text, file).parse(); }

}  // namespace igs::json
