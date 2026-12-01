#pragma once
#include <chrono>
#include <cstdio>
#include <ctime>
#include <string>

namespace gnfs {
// Host local wall time, including an explicit UTC offset. Compute the offset
// without %z, whose CRT formatting differs across Windows and Unix.
inline std::string log_stamp(){
 const auto now=std::chrono::system_clock::now();
 const auto sec=std::chrono::time_point_cast<std::chrono::seconds>(now);
 const auto ms=std::chrono::duration_cast<std::chrono::milliseconds>(now-sec).count();
 const std::time_t time=std::chrono::system_clock::to_time_t(sec);
 std::tm local{},utc{};
#ifdef _WIN32
 localtime_s(&local,&time);gmtime_s(&utc,&time);
#else
 localtime_r(&time,&local);gmtime_r(&time,&utc);
#endif
 utc.tm_isdst=local.tm_isdst;
 const long offset=long(std::difftime(time,std::mktime(&utc)));
 const long minutes=(offset<0?-offset:offset)/60;
 char date[32],result[64];std::strftime(date,sizeof date,"%Y-%m-%d %H:%M:%S",&local);
 std::snprintf(result,sizeof result,"[%s.%03lld%c%02ld:%02ld] ",date,
               static_cast<long long>(ms),offset<0?'-':'+',minutes/60,minutes%60);
 return result;
}
}
