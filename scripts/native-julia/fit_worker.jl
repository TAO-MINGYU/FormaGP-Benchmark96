include(ARGS[1])

for line in eachline(ARGS[2])
    arguments = String.(split(line,'\t'))
    try
        main(arguments)
    catch error
        println(stderr,"FIT_ERROR ",arguments[4]," ",arguments[3])
        Base.showerror(stderr,error,catch_backtrace())
        println(stderr)
    end
end
