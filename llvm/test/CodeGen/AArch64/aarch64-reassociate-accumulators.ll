; RUN: opt -passes=loop-unroll %s -o - | llc -O3 - -mtriple=arm64e-apple-darwin -o - | Filecheck %s

define i64 @uabal_i32_to_i64_accumulation(i32* %ptr1, i32* %ptr2) {
entry:
  br label %loop

loop:                                           ; Loop header
  %i = phi i32 [ 0, %entry ], [ %next_i, %loop ]
  %acc_phi = phi <2 x i64> [ zeroinitializer, %entry ], [ %acc_next, %loop ]

  ; Load values from ptr1 and ptr2
  %ptr1_i = getelementptr i32, i32* %ptr1, i32 %i
  %ptr2_i = getelementptr i32, i32* %ptr2, i32 %i
  %a = load <2 x i32>, <2 x i32>* %ptr1_i, align 1
  %b = load <2 x i32>, <2 x i32>* %ptr2_i, align 1

  ; Perform the intrinsic operation
  %vabd = tail call <2 x i32> @llvm.aarch64.neon.uabd.v2i32(<2 x i32> %a, <2 x i32> %b)
  %vmov = zext <2 x i32> %vabd to <2 x i64>
  %acc_next = add <2 x i64> %vmov, %acc_phi

  ; Increment loop counter and check the bound
  %next_i = add i32 %i, 2                          ; Increment by 4 (processing 4 elements per iteration)
  %cmp = icmp slt i32 %next_i, 16                  ; Loop for 8 iterations (4 elements per iteration → 8 * 4 = 32)
  br i1 %cmp, label %loop, label %exit

exit:                                             ; Exit block
  %reduce = call i64 @llvm.vector.reduce.add.v2i64(<2 x i64> %acc_next)
  ret i64 %reduce
}

; CHECK: uabdl.2d v1
; CHECK: uabdl.2d v0
; CHECK: uabdl.2d v2
; CHECK: uabal.2d v1
; CHECK: uabal.2d v0
; CHECK: uabal.2d v2
; CHECK: uabal.2d v1
; CHECK: uabal.2d v0
; CHECK: add.2d v1, v2, v1
; CHECK: add.2d v0, v1, v0
; CHECK: addp.2d 

define i16 @uabal2_accumulation(i8* %ptr1, i8* %ptr2) {
entry:
  br label %loop

loop:                                           ; Loop header
  %i = phi i32 [ 0, %entry ], [ %next_i, %loop ]
  %acc_phi_hi = phi <8 x i16> [ zeroinitializer, %entry ], [ %acc_next_hi, %loop ]
  %acc_phi_lo = phi <8 x i16> [ zeroinitializer, %entry ], [ %acc_next_lo, %loop ]

  ; Load values from ptr1 and ptr2
  %ptr1_i = getelementptr i8, i8* %ptr1, i32 %i
  %ptr2_i = getelementptr i8, i8* %ptr2, i32 %i
  %a = load <16 x i8>, <16 x i8>* %ptr1_i, align 1
  %b = load <16 x i8>, <16 x i8>* %ptr2_i, align 1

  ; Perform the intrinsic operation
  %a_hi = shufflevector <16 x i8> %a, <16 x i8> zeroinitializer, <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  %b_hi = shufflevector <16 x i8> %b, <16 x i8> zeroinitializer, <8 x i32> <i32 8, i32 9, i32 10, i32 11, i32 12, i32 13, i32 14, i32 15>
  %a_lo = shufflevector <16 x i8> %a, <16 x i8> zeroinitializer, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %b_lo = shufflevector <16 x i8> %b, <16 x i8> zeroinitializer, <8 x i32> <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %vabd_hi = tail call <8 x i8> @llvm.aarch64.neon.uabd.v8i8(<8 x i8> %a_hi, <8 x i8> %b_hi)
  %vabd_lo = tail call <8 x i8> @llvm.aarch64.neon.uabd.v8i8(<8 x i8> %a_lo, <8 x i8> %b_lo)
  %vmov_hi = zext <8 x i8> %vabd_hi to <8 x i16>
  %vmov_lo = zext <8 x i8> %vabd_lo to <8 x i16>
  %acc_next_hi = add <8 x i16> %vmov_hi, %acc_phi_hi
  %acc_next_lo = add <8 x i16> %vmov_lo, %acc_phi_lo

  ; Increment loop counter and check the bound
  %next_i = add i32 %i, 16                          ; Increment by 4 (processing 4 elements per iteration)
  %cmp = icmp slt i32 %next_i, 128                  ; Loop for 8 iterations (4 elements per iteration → 8 * 4 = 32)
  br i1 %cmp, label %loop, label %exit

exit:                                             ; Exit block
  %hi_plus_lo = add <8 x i16> %acc_next_hi, %acc_next_lo
  %reduce = call i16 @llvm.vector.reduce.add.v8i16(<8 x i16> %hi_plus_lo)
  ret i16 %reduce
}

; CHECK:  uabdl2.8h       v4
; CHECK:  uabdl.8h        v1 
; CHECK:  uabdl2.8h       v24
; CHECK:  uabdl2.8h       v25
; CHECK:  uabal2.8h       v4 
; CHECK:  uabal2.8h       v24
; CHECK:  uabal2.8h       v25
; CHECK:  uabal2.8h       v4
; CHECK:  uabal2.8h       v24
; CHECK:  add.8h          v4, v25, v4
; CHECK:  add.8h          v4, v4, v24
; CHECK:  uabdl.8h        v0
; CHECK:  uabdl.8h        v2
; CHECK:  uabal.8h        v1
; CHECK:  uabal.8h        v0
; CHECK:  uabal.8h        v2
; CHECK:  uabal.8h        v1
; CHECK:  uabal.8h        v0
; CHECK:  add.8h          v1, v2, v1
; CHECK:  add.8h          v0, v1, v0
; CHECK:  add.8h          v0, v4, v0
; CHECK:  addv.8h         h0, v0 

define i32 @uaba_accumulation(i32* %ptr1, i32* %ptr2) {
entry:
  br label %loop

loop:                                           ; Loop header
  %i = phi i32 [ 0, %entry ], [ %next_i, %loop ]
  %acc_phi = phi <4 x i32> [ zeroinitializer, %entry ], [ %acc_next, %loop ]

  ; Load values from ptr1 and ptr2
  %ptr1_i = getelementptr i32, i32* %ptr1, i32 %i
  %ptr2_i = getelementptr i32, i32* %ptr2, i32 %i
  %a = load <4 x i32>, <4 x i32>* %ptr1_i, align 1
  %b = load <4 x i32>, <4 x i32>* %ptr2_i, align 1

  ; Perform the intrinsic operation
  %vabd = tail call <4 x i32> @llvm.aarch64.neon.uabd.v4i32(<4 x i32> %a, <4 x i32> %b)
  %acc_next = add <4 x i32> %acc_phi, %vabd

  ; Increment loop counter and check the bound
  %next_i = add i32 %i, 4                          ; Increment by 4 (processing 4 elements per iteration)
  %cmp = icmp slt i32 %next_i, 32                  ; Loop for 8 iterations (4 elements per iteration → 8 * 4 = 32)
  br i1 %cmp, label %loop, label %exit

exit:                                             ; Exit block
  %reduce = call i32 @llvm.vector.reduce.add.v4i32(<4 x i32> %acc_next)
  ret i32 %reduce
}


declare <4 x i32> @llvm.aarch64.neon.uabd.v4i32(<4 x i32>, <4 x i32>) nounwind readnone

; CHECK: uabd.4s v0
; CHECK: uabd.4s v1
; CHECK: uabd.4s v2
; CHECK: uaba.4s v0
; CHECK: uaba.4s v1
; CHECK: uaba.4s v2
; CHECK: uaba.4s v0
; CHECK: uaba.4s v1
; CHECK: add.4s v0, v2, v0
; CHECK: add.4s v0, v0, v1
; CHECK: addv.4s 