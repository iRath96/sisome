// sisome window shim — the only Objective-C++ in the project. AppKit window
// with a CAMetalLayer; all rendering stays in the C++ runtime, this file just
// hands drawables across.
#import <AppKit/AppKit.h>
#import <QuartzCore/CAMetalLayer.h>

#include <sisome.hpp>

namespace sm {

struct window::Impl {
    NSWindow* win = nil;
    CAMetalLayer* layer = nil;
};

window::window(uint width, uint height, const char* title) : impl_(new Impl) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];

        NSRect rect = NSMakeRect(0, 0, width, height);
        impl_->win = [[NSWindow alloc]
            initWithContentRect:rect
                      styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                 NSWindowStyleMaskMiniaturizable)
                        backing:NSBackingStoreBuffered
                          defer:NO];
        impl_->win.title = [NSString stringWithUTF8String:title];
        impl_->win.releasedWhenClosed = NO;

        impl_->layer = [CAMetalLayer layer];
        impl_->layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
        impl_->layer.drawableSize = CGSizeMake(width, height);
        impl_->layer.framebufferOnly = NO;  // presented via a compute blit
        impl_->win.contentView.wantsLayer = YES;
        impl_->win.contentView.layer = impl_->layer;

        [impl_->win center];
        [impl_->win makeKeyAndOrderFront:nil];
        [NSApp activateIgnoringOtherApps:YES];
        [NSApp finishLaunching];
    }
}

window::~window() {
    @autoreleasepool {
        [impl_->win close];
        impl_->win = nil;
        impl_->layer = nil;
    }
    delete impl_;
}

bool window::frame() {
    @autoreleasepool {
        NSEvent* event;
        while ((event = [NSApp nextEventMatchingMask:NSEventMaskAny
                                            untilDate:nil
                                               inMode:NSDefaultRunLoopMode
                                              dequeue:YES]))
            [NSApp sendEvent:event];
        return impl_->win.isVisible;
    }
}

void window::present(device& dev, texture2d tex) {
    @autoreleasepool {
        if (!impl_->layer.device)
            impl_->layer.device = (__bridge id<MTLDevice>)dev.metal_device_raw();
        id<CAMetalDrawable> drawable = [impl_->layer nextDrawable];
        if (!drawable) return;
        dev.present_raw(tex.rec_, (__bridge void*)drawable.texture, (__bridge void*)drawable);
    }
}

}  // namespace sm
